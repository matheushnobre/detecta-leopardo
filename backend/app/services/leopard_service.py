
from pathlib import Path

from ultralytics import YOLO
from PIL import Image, UnidentifiedImageError
from io import BytesIO

class LeopardService:

    def __init__(self):
        BASE_DIR = Path(__file__).resolve().parents[2]
        MODEL_PATH = BASE_DIR / "models" / "model.pt"

        self.model = YOLO(str(MODEL_PATH))

    def detect(self, image_bytes: bytes):

        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise ValueError("Não foi possível processar a imagem.")

        results = self.model.predict(
            source=image,
            conf=0.5,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = result.names[class_id]

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bounding_box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }
                })

        return detections
