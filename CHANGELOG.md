# Changelog

## Unreleased

- Trained and calibrated the UnsafeBench CLIP head with validation-only TPE and three seeds.
- Added resumable image embedding extraction, source-specific and paired evaluation, a calibration figure, and a matched JPEG robustness experiment.

- Added Super SMS ingestion, a reproducible spam release experiment, and calibrated text classifiers.
- Added weighted six-label DistilBERT training, Ukrainian transfer evaluation, and an ONNX profile.
- Added frozen CLIP image inference, an UnsafeBench training path, bilingual OCR, and category fusion.
- Added FastAPI moderation, per-client policy, API keys, rate controls, content limits, and a local dashboard.
- Added Docker, API tests, reproducible benchmarks, and research acceptance documentation.
- Cached the fitted spam feature order at startup and measured latency against the preceding API revision.
- Verified the compact Docker container with bilingual OCR, authenticated requests, and visual review.
- Added training-only Jigsaw WordPiece and label-co-occurrence profiling and an SMS feature audit.
- Added a reviewed, restricted Qwen paraphrase pilot.
- Added FP32 and INT8 export and Captum regression coverage for a synthetic DistilBERT model. Preserve evaluation mode after the export.

## Repository baseline

- Added preprocessing, spam features and baselines, UCI exploration, tests, and the historical spam report.
