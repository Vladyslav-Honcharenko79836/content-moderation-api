# Project Status

**Base revision** `453b09e238436290d5389b22d1242cf21386f080`

**Scope** Isolated Cloud checkout of the Content Moderation API course project.

The CPU demonstration includes text and image endpoints, a dashboard, per-client policies, OCR, and score explanations. The repository contains training and evaluation code for the proposal's research profile. The [Proof Review](PROOF_REVIEW.md) is the acceptance record.

| Area | State |
|---|---|
| Spam | Super SMS release workflow, historical UCI reproduction, two linear baselines, calibration and character robustness. |
| Text toxicity | Full official Jigsaw split evaluation for the six-label linear baseline. Multilingual TextDetox binary results on five languages. |
| Neural text | Weighted DistilBERT training, Ukrainian transfer, ONNX export and optional Captum path implemented. The frozen CPU pilot was rejected for serving. A synthetic fixture verifies FP32 and INT8 export and Captum. Full training and final baseline comparison require more compute. |
| Image safety | The 11-category CLIP head was trained, calibrated and evaluated on authorized UnsafeBench. Binary unsafe F1 was 0.814 overall, 0.797 on LAION-5B and 0.827 on Lexica. Zero-shot F1 was 0.587 overall. The evaluated head is active in the native Cloud API with bilingual OCR. |
| OCR | English and Ukrainian EasyOCR runs in the Python profile. Tesseract is the compact Docker profile. |
| Integration | FastAPI, per-key policies and rate limits, logging without request content, and dashboard. Twenty-five tests pass in the neural-enabled environment. The compact Docker profile passed authenticated text and bilingual image OCR smoke tests. |
| CPU performance | Frozen feature selection reduced p95 loopback text latency from 63.1 to 11.2 ms in the one-client benchmark and from 70.7 to 22.8 ms with two concurrent requests. |
| Research acceptance | Partial. See the nine-gap and technical-specification checklist in the Proof Review. |
