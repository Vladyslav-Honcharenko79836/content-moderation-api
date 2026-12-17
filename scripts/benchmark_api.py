"""Measure request latency and concurrency against a running Cloud instance."""

import argparse
import io
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.evaluation import write_json

TEXTS = (
    "Thanks for your help. I will see you tomorrow.",
    "Congratulations! You won a free prize. Claim your reward at https://example.com.",
    "Вітаю! Дякую за допомогу.",
    "You are a stupid idiot and should leave this community.",
)


def test_image():
    image = Image.new("RGB", (850, 240), "white")
    font = ImageFont.truetype("DejaVuSans.ttf", 46)
    ImageDraw.Draw(image).text((40, 85), "Вітаю! Hello from Kyiv", font=font, fill="black")
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def benchmark(client, count, workers, issue):
    def send(index):
        start = perf_counter()
        response = issue(client, index)
        elapsed = (perf_counter() - start) * 1000
        return elapsed, response.status_code

    for index in range(min(count, 5)):
        send(index)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = list(pool.map(send, range(count)))
    duration = perf_counter() - start
    successful = [ms for ms, status in samples if status == 200]
    return {
        "requests": count, "workers": workers, "successful": len(successful),
        "status_counts": {str(status): sum(code == status for _, code in samples)
                          for status in sorted({status for _, status in samples})},
        "latency_ms": {name: float(np.percentile(successful, q)) if successful else None
                       for name, q in (("p50", 50), ("p95", 95), ("p99", 99))},
        "successful_requests_per_second": len(successful) / duration,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3100")
    parser.add_argument("--report", default="reports/api_benchmark.json")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--image-requests", type=int, default=20)
    args = parser.parse_args()
    key = os.getenv("BENCHMARK_API_KEY")
    headers = {"X-API-Key": key} if key else {}
    image = test_image()
    with httpx.Client(base_url=args.url, headers=headers, trust_env=False, timeout=30) as client:
        components = client.get("/health").raise_for_status().json()["components"]

        def text_request(client, index):
            return client.post("/v1/moderate/text", json={"text": TEXTS[index % len(TEXTS)]})

        def image_request(client, _index):
            return client.post("/v1/moderate/image", files={"file": ("sample.png", image, "image/png")})

        report = {"components": components, "machine": platform.machine(), "python": platform.python_version(),
                  "host": "Cloud Linux CPU, loopback HTTP, one Uvicorn worker",
                  "text_sequential": benchmark(client, args.requests, 1, text_request),
                  "text_concurrency_2": benchmark(client, args.requests, 2, text_request),
                  "image_sequential": benchmark(client, args.image_requests, 1, image_request)}
    write_json(args.report, report)


if __name__ == "__main__":
    main()
