"""Local OCR with coordinates and bounded image inputs."""

import csv
import io
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OCRSpan:
    text: str
    confidence: float
    box: list[int]


@dataclass(frozen=True)
class OCRResult:
    text: str
    spans: list[OCRSpan]
    unit: str
    image_size: tuple[int, int]


class OCR:
    def __init__(self, engine, path, languages):
        self.engine = engine
        self.reader = None
        if engine == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(languages.split("+"), gpu=False,
                                         model_storage_directory=str(path),
                                         user_network_directory=str(path / "user_network"),
                                         download_enabled=False, verbose=False)
        elif engine == "tesseract":
            self.binary = shutil.which("tesseract")
            if self.binary is None:
                raise RuntimeError("Tesseract is missing")
            available = subprocess.run([self.binary, "--list-langs"], capture_output=True,
                                       text=True, timeout=5, check=True).stdout.splitlines()[1:]
            self.languages = languages
            if set(languages.split("+")) - set(available):
                raise RuntimeError("Configured Tesseract language data is missing")
        else:
            raise ValueError("Unknown OCR engine")

    def read(self, image):
        image = image.copy()
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        if self.engine == "easyocr":
            lines = self.reader.readtext(np.asarray(image), detail=1, batch_size=1, workers=0)
            spans = [
                OCRSpan(text, float(confidence), [int(min(x for x, _ in bbox)), int(min(y for _, y in bbox)),
                                                   int(max(x for x, _ in bbox)), int(max(y for _, y in bbox))])
                for bbox, text, confidence in lines if text.strip()
            ]
        else:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
            completed = subprocess.run(
                [self.binary, "stdin", "stdout", "-l", self.languages, "--psm", "11", "tsv"],
                input=buffer.getvalue(), capture_output=True, timeout=8, check=True, env=environment,
            )
            rows = csv.DictReader(io.StringIO(completed.stdout.decode("utf-8")), delimiter="\t")
            spans = []
            for row in rows:
                if not row.get("text", "").strip() or float(row["conf"]) < 0:
                    continue
                x, y = int(row["left"]), int(row["top"])
                spans.append(OCRSpan(row["text"], float(row["conf"]) / 100,
                                     [x, y, x + int(row["width"]), y + int(row["height"])]))
        return OCRResult(" ".join(span.text for span in spans), spans, "ocr_input_pixels", image.size)
