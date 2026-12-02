from pathlib import Path
import threading

import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.data import create_transform, resolve_model_data_config


class MegaDescriptorExtractor:
    """Extrator de embeddings visuais para reidentificação usando MegaDescriptor."""

    DEFAULT_HUB_MODEL_ID = "hf-hub:BVRA/MegaDescriptor-T-224"
    DEFAULT_MODEL_NAME = "BVRA/MegaDescriptor-T-224"
    DEFAULT_MODEL_VERSION = "T-224"

    def __init__(
        self,
        hub_model_id: str = DEFAULT_HUB_MODEL_ID,
        model_name: str = DEFAULT_MODEL_NAME,
        model_version: str = DEFAULT_MODEL_VERSION,
        device: str | None = None,
    ) -> None:
        self.hub_model_id = hub_model_id
        self.model_name = model_name
        self.model_version = model_version
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._transform = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._transform is not None:
            return

        with self._lock:
            if self._model is not None and self._transform is not None:
                return

            model = timm.create_model(
                self.hub_model_id,
                pretrained=True,
                num_classes=0,
            )
            model = model.to(self.device)
            model.eval()

            data_config = resolve_model_data_config(model)
            transform = create_transform(**data_config, is_training=False)

            self._model = model
            self._transform = transform

    def extract_from_pil(self, image: Image.Image) -> list[float]:
        """Extrai o vetor de embedding L2-normalizado a partir de uma imagem PIL."""
        self._ensure_loaded()

        rgb_image = image.convert("RGB")
        image_tensor = self._transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            embedding = self._model(image_tensor)

        normalized = F.normalize(embedding, p=2, dim=1)
        return normalized.squeeze(0).cpu().tolist()

    def extract_from_path(self, image_path: str | Path) -> list[float]:
        """Extrai o vetor de embedding L2-normalizado a partir de um arquivo em disco."""
        with Image.open(image_path) as img:
            return self.extract_from_pil(img)


_default_extractor: MegaDescriptorExtractor | None = None


def extract_embedding(image_path: str | Path) -> torch.Tensor:
    """Função utilitária para extrair embedding como tensor PyTorch a partir de um caminho."""
    global _default_extractor
    if _default_extractor is None:
        _default_extractor = MegaDescriptorExtractor()

    vector = _default_extractor.extract_from_path(image_path)
    return torch.tensor([vector], dtype=torch.float32)
