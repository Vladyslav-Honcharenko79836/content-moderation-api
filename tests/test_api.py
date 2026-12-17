import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app
from src.policy import Policy, Score, decision_for
from src.vision import MAX_IMAGE_BYTES, InvalidImage, decode_image


class FixedService:
    def health(self):
        return {"spam": True, "toxicity": "linear", "image": "zero_shot", "ocr": "easyocr"}

    def moderate_text(self, text, policy, explain):
        item = Score(source="text:spam", native_label="spam", score=0.8,
                     threshold=0.6, score_type="temperature_scaled")
        evidence = {"spam_scam": [item]}
        action, triggered, provisional = decision_for(policy, evidence, [])
        return {
            "action": action, "triggered_categories": triggered, "provisional_categories": provisional,
            "scores": {"spam_scam": {"score": 0.8, "enabled": "spam_scam" in policy.enabled,
                                    "evidence": [item]}},
            "explanations": {}, "unavailable_checks": [], "ocr": None, "latency_ms": 1.0,
        }

    def moderate_image(self, image_bytes, policy, explain):
        decode_image(image_bytes)
        return self.moderate_text("", policy, explain)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("MODERATION_API_KEYS", raising=False)
    monkeypatch.delenv("MODERATION_REQUIRE_AUTH", raising=False)
    with TestClient(create_app(FixedService())) as active:
        yield active


def test_policy_override_changes_decision_on_identical_input(client):
    default = client.post("/v1/moderate/text", json={"text": "test"})
    community = client.post("/v1/moderate/text", json={"text": "test"},
                            headers={"X-Demo-Policy": "community"})
    assert default.json()["action"] == "block"
    assert community.json()["action"] == "allow"
    assert default.json()["scores"]["spam_scam"]["score"] == community.json()["scores"]["spam_scam"]["score"]


def test_malformed_request_does_not_echo_user_content(client):
    response = client.post("/v1/moderate/text", json={"text": {"secret": "content"}})
    assert response.status_code == 422
    assert "secret" not in response.text
    assert client.post("/v1/moderate/text", json={"text": "   "}).status_code == 422


def test_authentication_and_limits(monkeypatch, tmp_path):
    path = tmp_path / "policies.json"
    path.write_text('{"default":{"enabled":["spam_scam"],"rate_per_minute":1}}')
    monkeypatch.setenv("MODERATION_POLICIES", str(path))
    monkeypatch.setenv("MODERATION_API_KEYS", '{"first-key":"default","second-key":"default"}')
    with TestClient(create_app(FixedService())) as client:
        assert client.post("/v1/moderate/text", json={"text": "test"}).status_code == 401
        first = {"X-API-Key": "first-key", "X-Demo-Policy": "strict"}
        assert client.post("/v1/moderate/text", json={"text": "test"}, headers=first).status_code == 200
        assert client.post("/v1/moderate/text", json={"text": "test"}, headers=first).status_code == 429
        assert client.post("/v1/moderate/text", json={"text": "test"},
                           headers={"X-API-Key": "second-key"}).status_code == 200


def test_real_decoding_and_upload_limits(client):
    payload = io.BytesIO()
    Image.new("RGB", (50, 50), "white").save(payload, "PNG")
    response = client.post("/v1/moderate/image", files={"file": ("sample.png", payload.getvalue(), "image/png")})
    assert response.status_code == 200
    invalid = client.post("/v1/moderate/image", files={"file": ("sample.png", b"invalid", "image/png")})
    assert invalid.status_code == 422
    oversized = client.post("/v1/moderate/image", files={"file": ("sample.png", b"0" * (MAX_IMAGE_BYTES + 1))})
    assert oversized.status_code == 413
    longer = client.post("/v1/moderate/text", content=(b"x" * 70_000 for _ in range(1)))
    assert longer.status_code == 413


def test_animation_is_rejected():
    payload = io.BytesIO()
    first = Image.new("RGB", (15, 15), "white")
    second = Image.new("RGB", (15, 15), "red")
    first.save(payload, "PNG", save_all=True, append_images=[second])
    with pytest.raises(InvalidImage):
        decode_image(payload.getvalue())


def test_zero_shot_evidence_cannot_cause_automatic_block():
    policy = Policy(enabled={"sexual"})
    evidence = {"sexual": [Score(source="clip", native_label="Sexual", score=0.99,
                                 threshold=0.5, score_type="zero_shot")]}
    assert decision_for(policy, evidence, []) == ("review", [], ["sexual"])


def test_active_dimensions_are_bounded_without_upscaling_extreme_aspect_ratios():
    from src.vision import ClipEncoder

    clip = ClipEncoder.__new__(ClipEncoder)
    clip.mean = [0, 0, 0]
    clip.std = [1, 1, 1]
    result = clip.preprocess(Image.new("RGB", (20_000, 1), "white"))
    assert result.shape == (3, 224, 224)


def test_audit_log_excludes_input_content(client, caplog):
    content = "an input that should not appear in the audit"
    with caplog.at_level("INFO", logger="uvicorn.error.moderation"):
        assert client.post("/v1/moderate/text", json={"text": content}).status_code == 200
    assert "modality=text action=block latency_ms=" in caplog.text
    assert "spam_scam" in caplog.text
    assert content not in caplog.text
