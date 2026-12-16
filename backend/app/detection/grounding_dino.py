import os
import threading

from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


class GroundingDinoDetector:
    """Detector de leopardos zero-shot utilizando Grounding DINO."""

    DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
    DEFAULT_TEXT_LABELS = ("leopard",)
    DEFAULT_BOX_THRESHOLD = 0.35
    DEFAULT_TEXT_THRESHOLD = 0.25

    def __init__(
        self,
        model_id: str | None = None,
        text_labels: tuple[str, ...] | list[str] | None = None,
        box_threshold: float = DEFAULT_BOX_THRESHOLD,
        text_threshold: float = DEFAULT_TEXT_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv(
            "GROUNDING_DINO_MODEL_ID", self.DEFAULT_MODEL_ID
        )
        self.text_labels = list(text_labels or self.DEFAULT_TEXT_LABELS)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        with self._lock:
            if self._model is not None and self._processor is not None:
                return

            local_only = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
            processor = AutoProcessor.from_pretrained(
                self.model_id,
                local_files_only=local_only,
            )
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id,
                local_files_only=local_only,
            )
            model = model.to(self.device)
            model.eval()

            self._processor = processor
            self._model = model

    def detect(self, image: Image.Image) -> list[dict]:
        """Detecta leopardos em uma imagem PIL e retorna caixas no formato padrão."""
        self._ensure_loaded()

        rgb_image = image.convert("RGB")
        text_prompt = [self.text_labels]
        inputs = self._processor(
            images=rgb_image,
            text=text_prompt,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(rgb_image.height, rgb_image.width)],
        )

        detections: list[dict] = []
        if not results:
            return detections

        result = results[0]
        scores = result["scores"].tolist()
        boxes = result["boxes"].tolist()
        labels = result.get("text_labels") or ["leopard"] * len(boxes)

        for score, box, label in zip(scores, boxes, labels):
            x1, y1, x2, y2 = box
            clean_label = (label or "leopard").strip() or "leopard"
            detections.append({
                "class_id": 0,
                "class_name": clean_label,
                "confidence": float(score),
                "bounding_box": {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                },
            })

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections
