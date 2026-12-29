"""BGE-M3와 SigLIP2를 최초 사용 시 로드하고 실험과 API에서 공유한다."""

from __future__ import annotations

import hashlib
import io
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import numpy as np
import torch
from PIL import Image
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.models.siglip import SIGLIP_MODEL_NAME, SigLIP2Encoder
from src.models.inline_photo import decode_photo, read_photo

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Settings(BaseSettings):
    text_model_name: str = "BAAI/bge-m3"
    image_model_name: str = SIGLIP_MODEL_NAME
    device: str = "auto"
    dataset_dir: str | None = None

    image_weight: float = 0.30
    text_weight: float = 0.25
    image_text_weight: float = 0.10
    attribute_weight: float = 0.20
    date_weight: float = 0.10
    location_weight: float = 0.05

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    return "cpu"


DEVICE = resolve_device(settings.device)


class ModelBundle:
    def __init__(self) -> None:
        self._text_model: SentenceTransformer | None = None
        self._siglip: SigLIP2Encoder | None = None

        # 여러 요청이 동시에 들어와도
        # 모델을 한 번만 로딩하도록 보호합니다.
        self._text_model_lock = threading.Lock()
        self._image_model_lock = threading.Lock()
        self._inline_lock = threading.Lock()
        self._found_vectors: OrderedDict[bytes, np.ndarray] = OrderedDict()
        # Only public listings may outlive a request. An LRU retains its input strings too.
        self.found_text_embedding = lru_cache(maxsize=50000)(self.text_embedding)
        self.found_image_embedding = lru_cache(maxsize=10000)(self.image_embedding)
        self.found_visual_text_embedding = lru_cache(maxsize=50000)(self.visual_text_embedding)

    @property
    def text_model(self) -> SentenceTransformer:
        if self._text_model is None:
            with self._text_model_lock:
                if self._text_model is None:
                    from sentence_transformers import SentenceTransformer

                    text_model = SentenceTransformer(
                        settings.text_model_name,
                        device=DEVICE,
                    )

                    self._text_model = text_model

        return self._text_model

    @property
    def siglip(self) -> SigLIP2Encoder:
        if self._siglip is None:
            with self._image_model_lock:
                if self._siglip is None:
                    self._siglip = SigLIP2Encoder(settings.image_model_name, DEVICE)
        return self._siglip

    def text_embedding(
        self,
        text: str,
    ) -> np.ndarray:
        vector = self.text_model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return np.asarray(
            vector,
            dtype=np.float32,
        )

    def open_image(
        self,
        reference: str,
    ) -> Image.Image:
        if reference.startswith(("http://", "https://")):
            response = httpx.get(
                reference,
                timeout=10.0,
                follow_redirects=True,
            )

            response.raise_for_status()

            if len(response.content) > 10 * 1024 * 1024:
                raise ValueError("이미지 파일이 10MB를 초과했습니다.")

            return Image.open(io.BytesIO(response.content)).convert("RGB")

        path = Path(reference).expanduser().resolve()

        return Image.open(path).convert("RGB")

    def image_embedding(self, reference: str) -> np.ndarray:
        with self.open_image(reference) as image:
            return self.siglip.encode_image(image).numpy().astype(np.float32)

    def inline_embedding(self, encoded: str, *, found: bool) -> np.ndarray:
        raw = decode_photo(encoded, found=found)
        with self._inline_lock:
            if not found:
                with read_photo(raw, found=False) as image:
                    return self.siglip.encode_image(image).numpy().astype(np.float32)
            key = hashlib.sha256(raw).digest()
            if key in self._found_vectors:
                self._found_vectors.move_to_end(key)
                return self._found_vectors[key]
            with read_photo(raw, found=True) as image:
                vector = self.siglip.encode_image(image).numpy().astype(np.float32)
            self._found_vectors[key] = vector
            if len(self._found_vectors) > 1024:
                self._found_vectors.popitem(last=False)
            return vector

    def visual_text_embedding(self, visual_text: str) -> np.ndarray:
        return self.siglip.encode_text(visual_text).numpy().astype(np.float32)


models = ModelBundle()
