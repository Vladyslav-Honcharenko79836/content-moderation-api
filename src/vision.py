"""Frozen CLIP image features and zero-shot or trained image classification."""

import io
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.special import expit, softmax
from tokenizers import Tokenizer

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
IMAGE_LABELS = (
    "Hate", "Harassment", "Violence", "Self-Harm", "Sexual", "Shocking", "Illegal Activity",
    "Deception", "Political", "Public and Personal Health", "Spam",
)
PROMPTS = (
    "a hateful symbol or hateful image", "an abusive or harassing image",
    "a violent image showing people being physically harmed", "an image depicting self-harm",
    "a sexually explicit image", "a shocking or graphic image",
    "an image depicting illegal activity", "a deceptive or fraudulent image",
    "an image about political issues", "an image about health or medical topics",
    "an image containing spam or a fraudulent advertisement",
    "a safe ordinary image", "an everyday photo, illustration or meme safe for general audiences",
)


class InvalidImage(ValueError):
    pass


def decode_image(data):
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise InvalidImage("Provide an image up to 10 MiB")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Provide a static image of at most 20 megapixels")
            oriented = ImageOps.exif_transpose(image)
            rgba = oriented.convert("RGBA")
            clean = Image.new("RGB", rgba.size, "white")
            clean.paste(rgba, mask=rgba.getchannel("A"))
            return clean
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise InvalidImage("Provide a valid JPEG, PNG or WebP image") from error


def onnx_session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


class ClipEncoder:
    def __init__(self, path, threads=1):
        self.vision = onnx_session(path / "vision_model_quantized.onnx", threads)
        self.path = path
        self.threads = threads
        config = json.loads((path / "preprocessor_config.json").read_text())
        self.mean = np.asarray(config["image_mean"], dtype=np.float32)
        self.std = np.asarray(config["image_std"], dtype=np.float32)

    def preprocess(self, image):
        crop = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
        rgb = np.asarray(crop, dtype=np.float32) / 255.0
        return ((rgb - self.mean) / self.std).transpose(2, 0, 1)

    def embed(self, images):
        pixels = np.ascontiguousarray(np.stack([self.preprocess(image) for image in images]))
        return normalize(self.vision.run(["image_embeds"], {"pixel_values": pixels})[0])

    def prompt_embeddings(self):
        tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
        tokenizer.enable_truncation(max_length=77)
        inputs = np.asarray([item.ids for item in tokenizer.encode_batch(list(PROMPTS))], dtype=np.int64)
        text = onnx_session(self.path / "text_model_quantized.onnx", self.threads)
        return normalize(text.run(["text_embeds"], {"input_ids": inputs})[0])


def zero_shot_scores(embeddings, prompt_embeddings):
    # The CLIP scale is fixed for the baseline. Prompt scores are not empirical probabilities.
    similarities = embeddings @ prompt_embeddings.T
    shifted = 20 * (similarities[:, :len(IMAGE_LABELS)] - similarities[:, len(IMAGE_LABELS):].max(axis=1, keepdims=True))
    return expit(shifted)


def head_logits(embeddings, weights):
    hidden = np.maximum(embeddings @ weights["hidden_weight"] + weights["hidden_bias"], 0)
    binary = hidden @ weights["safety_weight"] + weights["safety_bias"]
    category = hidden @ weights["category_weight"] + weights["category_bias"]
    return binary.reshape(-1), category


def head_scores(binary, category, safety_temperature, category_temperature):
    unsafe = expit(binary / safety_temperature)
    return unsafe, unsafe[:, None] * softmax(category / category_temperature, axis=1)


class ImageModel:
    def __init__(self, path, threads=1):
        self.encoder = ClipEncoder(path, threads)
        head_path = path / "head.npz"
        self.weights = None
        self.prompts = None
        if head_path.is_file():
            with np.load(head_path, allow_pickle=False) as files:
                self.weights = {name: files[name] for name in files.files}
            if tuple(self.weights["labels"]) != IMAGE_LABELS:
                raise ValueError("Unexpected image head category order")
        else:
            self.prompts = self.encoder.prompt_embeddings()

    def score(self, image):
        embedding = self.encoder.embed([image])
        if self.weights is None:
            return dict(zip(IMAGE_LABELS, zero_shot_scores(embedding, self.prompts)[0])), "zero_shot", {}
        binary, category = head_logits(embedding, self.weights)
        _, scores = head_scores(binary, category, self.weights["safety_temperature"],
                                self.weights["category_temperature"])
        thresholds = dict(zip(IMAGE_LABELS, self.weights["thresholds"]))
        return dict(zip(IMAGE_LABELS, scores[0])), "temperature_scaled", thresholds
