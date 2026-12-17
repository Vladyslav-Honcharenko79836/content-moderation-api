"""Authenticated FastAPI gateway and local demonstration dashboard."""

import hashlib
import hmac
import json
import logging
import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.policy import Category, Policy, Score
from src.preprocessing import deobfuscate
from src.service import MAX_TEXT_LENGTH, ModerationService
from src.vision import MAX_IMAGE_BYTES, InvalidImage

LOGGER = logging.getLogger("uvicorn.error.moderation")
WEB_DIR = Path(__file__).parent / "web"
KEY = APIKeyHeader(name="X-API-Key", auto_error=False)


class TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    explain: bool = False

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not deobfuscate(value).strip():
            raise ValueError("Text must contain visible content")
        return value


class CategoryResult(BaseModel):
    score: float
    enabled: bool
    evidence: list[Score]


class ModerationResult(BaseModel):
    action: Literal["allow", "block", "review"]
    triggered_categories: list[Category]
    provisional_categories: list[Category]
    scores: dict[Category, CategoryResult]
    unavailable_checks: list[str]
    explanations: dict
    ocr: dict | None
    latency_ms: float


class ClientLimit:
    def __init__(self):
        self.lock = Lock()
        self.windows = defaultdict(deque)

    def permit(self, client, limit):
        now = monotonic()
        with self.lock:
            times = self.windows[client]
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= limit:
                return False
            times.append(now)
            return True


class BodyLimit:
    """Bound bytes before FastAPI parses text or multipart uploads."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or path.rstrip("/") not in {
            "/v1/moderate/text", "/v1/moderate/image"
        }:
            return await self.app(scope, receive, send)
        limit = MAX_IMAGE_BYTES + 64 * 1024 if path.rstrip("/").endswith("image") else 64 * 1024
        headers = dict(scope["headers"])
        length = headers.get(b"content-length")
        if length is not None and (not length.isdigit() or int(length) > limit):
            response = JSONResponse({"detail": "Request body exceeds the allowed size"}, status_code=413)
            return await response(scope, receive, send)

        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Request body exceeds the allowed size")
            return message

        return await self.app(scope, bounded_receive, send)


def configure():
    policies = Policy.from_file(Path(os.getenv("MODERATION_POLICIES", "configs/policies.json")))
    keys = json.loads(os.getenv("MODERATION_API_KEYS", "{}"))
    if not isinstance(keys, dict) or any(
        not isinstance(client, str) or not key or client not in policies for key, client in keys.items()
    ):
        raise ValueError("API keys must map to existing policy names")
    if os.getenv("MODERATION_REQUIRE_AUTH", "0") == "1" and not keys:
        raise ValueError("Configure MODERATION_API_KEYS before enabling mandatory authentication")
    hashed = {hashlib.sha256(key.encode()).digest(): client for key, client in keys.items()}
    return policies, hashed


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.policies, app.state.keys = configure()
        app.state.limit = ClientLimit()
        app.state.work_slots = BoundedSemaphore(2)
        app.state.service = service if service is not None else ModerationService(
            os.getenv("MODERATION_MODELS", "models"),
            os.getenv("MODERATION_OCR", "easyocr"),
            os.getenv("MODERATION_OCR_LANGS", "en+uk"),
            int(os.getenv("MODERATION_ONNX_THREADS", "1")),
            os.getenv("MODERATION_INTEGRATED_GRADIENTS", "0") == "1",
        )
        yield

    app = FastAPI(title="Content Moderation API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(BodyLimit)
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _error):
        return JSONResponse({"detail": "Invalid request. Check the content type and request fields."}, status_code=422)

    async def client_policy(request: Request, key: Annotated[str | None, Depends(KEY)]):
        state = request.app.state
        client = "default"
        if state.keys:
            candidate = hashlib.sha256((key or "").encode()).digest()
            client = None
            for known, policy_name in state.keys.items():
                if hmac.compare_digest(known, candidate):
                    client = policy_name
            if client is None:
                raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "APIKey"})
        else:
            profile = request.headers.get("X-Demo-Policy", "default")
            if profile not in state.policies:
                raise HTTPException(422, "Unknown demo policy")
            client = profile
        policy = state.policies[client]
        limit_key = (client, candidate) if state.keys else client
        if not state.limit.permit(limit_key, policy.rate_per_minute):
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
        return policy

    def audit(modality, result):
        LOGGER.info("moderation modality=%s action=%s latency_ms=%.3f scores=%s",
                    modality, result["action"], result["latency_ms"],
                    {name: round(item["score"], 5) for name, item in result["scores"].items()})

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health():
        state = app.state.service.health()
        return {"components": state, "auth_required": bool(app.state.keys),
                "demo_policies": sorted(app.state.policies) if not app.state.keys else []}

    @app.get("/ready")
    def ready():
        state = app.state.service.health()
        available = (
            state["spam"] and state["toxicity"] != "unavailable"
            and state["image"] != "unavailable" and state["ocr"] != "unavailable"
        )
        return JSONResponse({"ready": bool(available), "image_profile": state["image"]},
                            status_code=200 if available else 503)

    def execute(method, *args):
        if not app.state.work_slots.acquire(blocking=False):
            raise HTTPException(503, "Inference capacity is busy", headers={"Retry-After": "1"})
        try:
            return method(*args)
        finally:
            app.state.work_slots.release()

    @app.post("/v1/moderate/text", response_model=ModerationResult)
    def moderate_text(inputs: TextRequest, background: BackgroundTasks, policy: Policy = Depends(client_policy)):
        result = execute(app.state.service.moderate_text, inputs.text, policy, inputs.explain)
        background.add_task(audit, "text", result)
        return result

    @app.post("/v1/moderate/image", response_model=ModerationResult)
    async def moderate_image(
        background: BackgroundTasks,
        file: Annotated[UploadFile, File()],
        explain: Annotated[bool, Form()] = False,
        policy: Policy = Depends(client_policy),
    ):
        try:
            data = await file.read(MAX_IMAGE_BYTES + 1)
        finally:
            await file.close()
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image exceeds 10 MiB")
        try:
            result = await run_in_threadpool(execute, app.state.service.moderate_image, data, policy, explain)
        except InvalidImage as error:
            raise HTTPException(422, str(error)) from error
        background.add_task(audit, "image", result)
        return result

    return app


app = create_app()
