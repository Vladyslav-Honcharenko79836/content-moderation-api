# Content Moderation API

Machine Learning course project at Vistula University. The service checks text and static images for policy violations. It serves a local dashboard at `/` and an OpenAPI reference at `/docs`.

**Team** Vladyslav Honcharenko, Maksym Tur, Arsenii Kravets, Nazar Koldun, Denys Pavlenko

**Instructor** Kumar Nalinaksh

## Run the Cloud CPU profile

From the repository root with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-neural.txt
python -m scripts.fetch_assets uci super_sms jigsaw textdetox clip easyocr
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.train_spam_release \
  --dataset super-sms --data data/raw/super_sms/super_sms_dataset.csv \
  --text-column SMSes --label-column Labels --encoding latin-1 --report reports/spam_super_sms.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.train_toxicity_linear
pytest -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uvicorn src.api:app --host 127.0.0.1 --port 3000 --no-access-log
```

The CPU profile uses a sparse spam classifier, a six-label Jigsaw baseline with a multilingual TextDetox classifier, frozen quantized CLIP, and EasyOCR for English and Ukrainian. With a trained head at `models/clip/head.npz`, the image endpoint returns temperature-scaled category scores. When the head is absent, zero-shot evidence remains provisional and unresolved visual decisions go to `review`.

## API

```bash
curl -sS http://127.0.0.1:3000/v1/moderate/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"Thanks for your help.","explain":true}'

curl -sS http://127.0.0.1:3000/v1/moderate/image \
  -F 'file=@/path/to/image.png' -F 'explain=true'
```

Both routes return the action, triggered categories, evidence, and measured server-side latency. The image route accepts static JPEG, PNG or WebP up to 10 MiB and 20 megapixels. `explain` includes text feature contributions and, for an image with text, OCR text and bounding boxes. Example policy profiles are in [configs/policies.json](configs/policies.json). Each score includes its source, score type, and effective threshold.

The policy engine evaluates enabled categories and takes the strongest eligible evidence. Client overrides apply one threshold across sources for a category. With no override, each branch uses its validation-derived threshold. A zero-shot signal can trigger review. A calibrated signal can trigger a block. Scores from two sources retain their provenance when displayed together. A maximum across separately calibrated sources has its own calibration requirements.

For authenticated operation, set `MODERATION_API_KEYS` to a JSON object mapping keys to policy names and set `MODERATION_REQUIRE_AUTH=1`. Send the key in `X-API-Key`. Keep keys outside source control. The local demo uses `X-Demo-Policy` only when authentication is disabled. Rate limit counters are process-local. Run one worker for the measured profile. `/health` lists components and `/ready` checks that the active profile has its runtime dependencies. The service loads models from `MODERATION_MODELS` and policy JSON from `MODERATION_POLICIES`. Mount only trusted model artifacts because Joblib loads Python objects.

## Docker

The compact container uses Tesseract with English and Ukrainian language packs. It uses the same text and visual models. Build it on an ordinary Docker host and mount the model directory read-only with files readable by the container user.

```bash
docker build -t content-moderation-api .
docker run --rm -p 127.0.0.1:3000:3000 \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  content-moderation-api
```

For a managed proxy that supplies a session CA, pass the trusted bundle with
`docker build --secret id=pip_ca,src=/etc/ssl/certs/ca-certificates.crt -t content-moderation-api .`.
The build uses the CA as a temporary secret.

EasyOCR and optional Captum explanations run in the Python neural profile. Set `MODERATION_OCR=tesseract` and `MODERATION_OCR_LANGS=eng+ukr` for equivalent local container OCR. Set `MODERATION_INTEGRATED_GRADIENTS=1` with exported DistilBERT and its PyTorch weights to explain flagged neural labels. Explanation latency is separate from the short-text target.

## Repeat the CPU experiments

```bash
python -m scripts.fetch_assets super_sms jigsaw distilbert_tokenizer
python -m scripts.describe_text_datasets
python -m scripts.plot_text_data_profile
```

To compare serving revisions, run the two revisions with the same model paths, policy configuration, and Uvicorn settings on ports 3103 and 3104. Use a local test policy sized for the benchmark requests. The comparison also checks explanation parity and can check every clean and obfuscated held-out spam logit when the corpus path is supplied.

```bash
python -m scripts.compare_text_serving --requests 90 --rounds 3 \
  --super-sms data/raw/super_sms/super_sms_dataset.csv
```

## Full research protocol

```bash
python -m scripts.fetch_assets distilbert_base flan
python -m scripts.train_distilbert
python -m scripts.train_image --train data/raw/unsafebench/train.parquet \
  --test data/raw/unsafebench/test.parquet --trials 30 --additional-seeds 43 44
python -m scripts.plot_unsafebench
python -m scripts.check_image_jpeg_robustness --train data/raw/unsafebench/train.parquet \
  --test data/raw/unsafebench/test.parquet --artifact models/clip/head.npz
python -m scripts.evaluate_rewrites --data data/raw/super_sms/super_sms_dataset.csv
```

DistilBERT training defaults to the full Jigsaw train partition, 256 tokens, weighted BCE, early stopping, Ukrainian transfer evaluation, and quantized ONNX export. Use an accelerator for the full workload. UnsafeBench files must come from an authorized account. CLIP feature extraction can resume from checkpoints in `data/raw/clip_cache/`. The image trainer selects parameters on a training-derived fold and fits temperatures on a separate fold. The primary seed is chosen before test evaluation. Use `--artifact PATH` to stage a candidate outside the serving directory, or `--report-only` to skip saving weights. Run the spam training command with `--trials 50` for the TPE search. Keep generated rewrite pairs under `data/raw/`; independently assess whether each rewrite preserves its original label before using it as benchmark evidence.

For the second rewrite pilot, run the pinned Qwen GGUF file through a local llama.cpp
b7088 server, aliased as `qwen-commercial` on port 3105. The scorer uses the reviewed
pair IDs and keeps the raw pair payload outside Git.

```bash
python -m scripts.fetch_assets qwen_rewrite
llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 \
  --port 3105 --alias qwen-commercial --ctx-size 1024 --threads 2 --parallel 1 --no-webui --log-disable
python -m scripts.rewrite_commercial_sms generate
python -m scripts.rewrite_commercial_sms evaluate --review reports/commercial_rewrite_review.json
```

[llama.cpp b7088 release](https://github.com/ggml-org/llama.cpp/releases/tag/b7088)

The original `python -m scripts.train_spam` remains available for reproducing the repository's historical UCI report. [Data setup](data/README.md) · [Project status](PROJECT_STATUS.md) · [Proof review](PROOF_REVIEW.md)
