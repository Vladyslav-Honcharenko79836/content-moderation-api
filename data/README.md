# Data and model provenance

Put local input files under `data/raw/` and trained artifacts under `models/`. These directories ignore generated content in Git. Raw data and third-party weights are excluded from the source delivery.

| Input | Reproduction | Use |
|---|---|---|
| UCI SMS Spam Collection | `python -m scripts.fetch_assets uci` | Historical comparison |
| Super SMS | `python -m scripts.fetch_assets super_sms` | Main spam training and evaluation. Kaggle mirror with verified SHA-256. |
| Jigsaw Toxic Comment Classification | `python -m scripts.fetch_assets jigsaw` | English six-label baseline and DistilBERT. Uses original competition CSVs from a pinned mirror. |
| TextDetox multilingual toxicity | `python -m scripts.fetch_assets textdetox` | English, Ukrainian, German, Spanish and French. Only a binary toxicity label is available. |
| UnsafeBench | Obtain authorization at [the source](https://huggingface.co/datasets/yiting/UnsafeBench) and place the official parquet files in `data/raw/unsafebench/` | Image safety and 11-category training, calibration and source-specific held-out evaluation |
| CLIP ViT-B/32 | `python -m scripts.fetch_assets clip` | Pinned ONNX export, quantized image and text encoders. |
| DistilBERT multilingual cased | `python -m scripts.fetch_assets distilbert_base` | Pinned upstream pretrained weights for six-label fine-tuning. |
| EasyOCR | `python -m scripts.fetch_assets easyocr` | English and Ukrainian text extraction. Uses EasyOCR's release downloads. |
| Qwen 2.5 1.5B Q4 | `python -m scripts.fetch_assets qwen_rewrite` | Restricted, locally generated commercial paraphrase pilot. The weights and raw pairs stay outside Git. |
| FLAN-T5 Small | `python -m scripts.fetch_assets flan` | Optional local rewrite pilot. |

The verified Super SMS mirror contains 67,010 parsed rows with two missing labels, before normalization and deduplication. The proposal cites 67,018. A second mirror reports the same parsed shape and class counts but has a different file hash. Claims in the spam report apply to the pinned mirror only. UCI overlaps the main corpus and is never treated as an independent external test of the Super SMS model.

Jigsaw rows carrying `-1` labels are excluded. Remaining official Jigsaw test rows are retained after deduplication and conflict removal, and normalized keys found in the official test are removed from training. TextDetox is de-duplicated across languages and against Jigsaw. The image trainer uses a perceptual hash to detect near duplicates within and across the official splits and records removals.

The datasets can contain offensive material. Keep raw comments, messages, images, and model-generated variants local to authorized research environments. Reports contain aggregate metrics only.

The image study uses the official UnsafeBench revision `9f4560ae90059237eb5eafc6bd8108c78639d180`. Rename the downloaded `data/train-00000-of-00001.parquet` and `data/test-00000-of-00001.parquet` to `train.parquet` and `test.parquet` under `data/raw/unsafebench/`. The expected SHA-256 values are:

| Split | SHA-256 |
|---|---|
| Train | `72dd27c62b085c8b6715131ffd7ea660a3a1652bf172fe17fc7ec92ca67b7fd4` |
| Test | `c1fd60ac62277a45c568d670adb60824881a05f4e041148a08f2547278b8f59c` |

The repository records aggregate results and split audits. The raw images, feature caches, and trained weights stay in the local Cloud checkout.
