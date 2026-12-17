"""Fetch pinned public data and model assets into ignored local directories."""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

UCI = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
JIGSAW = (
    "datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge",
    "50f3c926ec8c07b440cb17b55d8cd80e8484497e",
)
TEXTDETOX = (
    "datasets/textdetox/multilingual_toxicity_dataset",
    "01907546324b0330d2d8b7669648cc18823323e5",
)
CLIP = ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523")
DISTILBERT = (
    "tanishq26/distilbert-base-multilingual-cased-toxicity-onnx",
    "0524560060775803ab5c1dfbaeccad98c38308fb",
)


def download(url, target):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded {target}", flush=True)


def hf(source, remote_path, target):
    repository, revision = source
    download(f"https://huggingface.co/{repository}/resolve/{revision}/{remote_path}", target)


def uci(root):
    target = root / "SMSSpamCollection"
    if target.is_file():
        return
    with urllib.request.urlopen(UCI, timeout=60) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
            root.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read("SMSSpamCollection"))
    print(f"Downloaded {target}", flush=True)


def jigsaw(root):
    path = root / "jigsaw"
    for name in ("train.csv", "test.csv", "test_labels.csv"):
        hf(JIGSAW, name, path / name)


def textdetox(root):
    for language in ("en", "uk", "de", "es", "fr"):
        hf(TEXTDETOX, f"data/{language}-00000-of-00001.parquet", root / "textdetox" / f"{language}.parquet")


def clip(root):
    for name in (
        "onnx/vision_model_quantized.onnx",
        "onnx/text_model_quantized.onnx",
        "tokenizer.json",
        "preprocessor_config.json",
    ):
        hf(CLIP, name, root / "clip" / Path(name).name)


def distilbert(root):
    for name in ("model.onnx", "config.json", "tokenizer.json"):
        hf(DISTILBERT, name, root / "distilbert_baseline" / name)


def super_sms(root):
    path = root / "super_sms"
    target = path / "super_sms_dataset.csv"
    if target.is_file():
        return
    archive_path = path / "super-sms-v1.zip"
    download("https://www.kaggle.com/api/v1/datasets/download/jayaprakashpondy/super-sms?datasetVersionNumber=1", archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        content = archive.read("super_sms_dataset.csv")
    if hashlib.sha256(content).hexdigest() != "5ab98d7d0a619cf84a8af1a2f0c03e7da5e1d5aa9d30d6e9e343461c047488d9":
        raise ValueError("Super SMS mirror content differs from the verified revision")
    target.write_bytes(content)


def distilbert_base(root):
    source = ("distilbert/distilbert-base-multilingual-cased", "45c032ab32cc946ad88a166f7cb282f58c753c2e")
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"):
        hf(source, name, root / "distilbert_base" / name)


def distilbert_tokenizer(root):
    source = ("distilbert/distilbert-base-multilingual-cased", "45c032ab32cc946ad88a166f7cb282f58c753c2e")
    hf(source, "tokenizer.json", root / "distilbert_base" / "tokenizer.json")


def qwen_rewrite(root):
    source = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9")
    name = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    path = root / name
    hf(source, name, path)
    if digest(path) != "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e":
        raise ValueError("Qwen GGUF checksum does not match the pinned release")


def flan(root):
    source = ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab")
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "generation_config.json", "special_tokens_map.json"):
        hf(source, name, root / "flan_t5_small" / name)


def easyocr(root):
    from easyocr import Reader

    path = root / "easyocr"
    Reader(["en", "uk"], gpu=False, model_storage_directory=str(path),
           user_network_directory=str(path / "user_network"), verbose=False)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", choices=("uci", "super_sms", "jigsaw", "textdetox", "clip", "distilbert",
                                        "distilbert_base", "distilbert_tokenizer", "easyocr", "flan", "qwen_rewrite"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    for name in args.assets:
        root = args.models_dir if name in {"clip", "distilbert", "distilbert_base", "distilbert_tokenizer", "easyocr", "flan", "qwen_rewrite"} else args.data_dir
        globals()[name](root)


if __name__ == "__main__":
    main()
