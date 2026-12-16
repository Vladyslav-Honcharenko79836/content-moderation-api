# Content Moderation API

Group project for the Machine Learning course (Engineering of Artificial Intelligence), Vistula University.
Instructor: Kumar Nalinaksh.

A machine learning API that checks text and images for spam, toxicity and prohibited content.
The full plan (literature review, gap analysis G1-G9, architecture, equations) is in our
document *Content Moderation API - Literature Review, Gap Analysis and Proposed Solution*.
Section and equation numbers in the code comments refer to that document.

**Team:** Vladyslav Honcharenko, Maksym Tur, Arsenii Kravets, Nazar Koldun, Denys Pavlenko

## Planned system (short version)

| Branch | Model | Dataset |
|---|---|---|
| Spam / scam | TF-IDF (word + char n-grams) + logistic regression | Super SMS [14], UCI SMS [21] |
| Text toxicity | multilingual DistilBERT, 6 labels | Jigsaw [19], TextDetox UA [20] |
| Images | frozen CLIP ViT-B/32 + MLP head, OCR for text in images | UnsafeBench [9] |

All scores -> temperature scaling -> shared categories (Table 4) -> per-client policy engine -> FastAPI.

## Current status

Done so far (first milestone):

- [x] repo structure
- [x] text preprocessing from Table 6 (NFKC, zero-width chars, homoglyphs, leetspeak, placeholders) + unit tests
- [x] hand-made spam features (section 4.4)
- [x] spam model pipeline (TF-IDF word 1-2 + char 2-5, chi2 top-k, z-scored features, LR)
- [x] two spam baselines from Table 10 (Naive Bayes, word-only LR)
- [x] obfuscated test set generator for robustness (G7, Eq. 27)
- [x] EDA notebook for SMS data
- [x] first results on the UCI SMS data (see below)

First results (UCI SMS, 5171 messages after removing 403 duplicates, 80/10/10 split, threshold 0.5, no tuning yet):

| Model | Test F1 (95% CI) | F1 on obfuscated test | ΔF1 |
|---|---|---|---|
| TF-IDF + Naive Bayes | 0.778 (0.681-0.857) | 0.718 | 0.059 |
| word-only TF-IDF + LR | 0.835 (0.752-0.903) | 0.771 | 0.064 |
| **our spam model** | **0.945 (0.899-0.981)** | **0.945** | **0.000** |

The test set has only 518 messages, so the confidence intervals are wide. These numbers
are only a first check, the real results must come from Super SMS.

## TODO (who takes what - write your name)

**Spam branch**
- [ ] download Super SMS [14] and write `load_super_sms()` in `src/data.py`
- [ ] Optuna TPE tuning, ~50 trials, search space from Table 8 (use only validation set!)
- [ ] temperature scaling (Eq. 17) + ECE (Eq. 18) + reliability diagram
- [ ] threshold per category on validation (Eq. 20)
- [ ] LLM-rewritten robustness set (spam and ham)
- [ ] linear SHAP explanation (Eq. 23)

**Toxicity branch** (needs Colab GPU)
- [ ] EDA on Jigsaw: label co-occurrence heatmap, token length (how many cut at 256)
- [ ] TF-IDF + LR baseline per label
- [ ] fine-tune `distilbert-base-multilingual-cased` with weighted BCE (Eq. 11), AdamW, warm-up (Eq. 16), early stopping
- [ ] Ukrainian TextDetox: zero-shot and after fine-tuning (G5)
- [ ] Integrated Gradients with Captum (Eq. 22)

**Image branch** (needs UnsafeBench access request on Hugging Face)
- [ ] request access to UnsafeBench
- [ ] cache CLIP embeddings, train MLP head (Eq. 9, 10, 13)
- [ ] zero-shot CLIP baseline
- [ ] EasyOCR for text in images, max fusion (Eq. 19)
- [ ] results separately for real vs AI-generated images (G6)

**API / deployment**
- [ ] shared categories (Table 4) + policy engine (Eq. 21) with JSON configs per client
- [ ] FastAPI `/v1/moderate/text` and `/v1/moderate/image`
- [ ] API key + rate limit, logging without raw text
- [ ] ONNX export + int8, latency p50/p95 with Locust
- [ ] Dockerfile

## Project structure

```
content-moderation-api/
├── data/raw/            # datasets (not in git, see data/README.md)
├── models/              # trained models (not in git)
├── notebooks/           # EDA and Colab notebooks
├── reports/             # results json + figures
├── scripts/             # training / evaluation scripts
├── src/                 # preprocessing, features, models
└── tests/               # pytest
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# put the UCI file into data/raw/SMSSpamCollection (see data/README.md)
python -m scripts.train_spam
pytest
```

Run everything from the repo root, otherwise `src` imports do not work.

## Working together

- don't push to `main` directly: make a branch (`spam-optuna`, `toxicity-colab`, ...) and open a pull request
- don't commit datasets or model files (they are in `.gitignore`)
- run `pytest` before the pull request
- if you change the plan, update the TODO list above
