from PIL import Image
import torch

from app.detection.grounding_dino import GroundingDinoDetector


class _FakeBatch(dict):
    def __init__(self, data: dict) -> None:
        super().__init__(data)
        self.input_ids = data["input_ids"]

    def to(self, device: str):
        return self


class _FakeProcessor:
    def __init__(self, raw_results: list[dict]) -> None:
        self._raw_results = raw_results
        self.last_text = None
        self.last_threshold = None
        self.last_text_threshold = None
        self.last_target_sizes = None

    def __call__(self, images, text, return_tensors: str = "pt"):
        self.last_text = text
        return _FakeBatch({"input_ids": torch.tensor([[101, 200, 102]])})

    def post_process_grounded_object_detection(
        self,
        outputs,
        input_ids,
        threshold: float,
        text_threshold: float,
        target_sizes,
    ):
        self.last_threshold = threshold
        self.last_text_threshold = text_threshold
        self.last_target_sizes = target_sizes
        return self._raw_results


class _FakeModel:
    def __call__(self, **inputs):
        return {"logits": torch.zeros((1, 1, 1))}


def test_grounding_dino_detector_formats_and_sorts_detections():
    processor = _FakeProcessor([
        {
            "scores": torch.tensor([0.52, 0.87]),
            "boxes": torch.tensor([
                [10.0, 20.0, 80.0, 90.0],
                [100.0, 50.0, 220.0, 180.0],
            ]),
            "text_labels": ["leopard", "leopard"],
        }
    ])
    detector = GroundingDinoDetector(
        box_threshold=0.4,
        text_threshold=0.3,
        device="cpu",
    )
    detector._processor = processor
    detector._model = _FakeModel()

    image = Image.new("RGB", (320, 240), color=(120, 100, 80))
    detections = detector.detect(image)

    assert processor.last_text == [["leopard"]]
    assert processor.last_threshold == 0.4
    assert processor.last_text_threshold == 0.3
    assert processor.last_target_sizes == [(240, 320)]

    assert len(detections) == 2
    assert detections[0]["confidence"] > detections[1]["confidence"]
    assert detections[0]["class_id"] == 0
    assert detections[0]["class_name"] == "leopard"
    assert detections[0]["bounding_box"] == {
        "x1": 100.0,
        "y1": 50.0,
        "x2": 220.0,
        "y2": 180.0,
    }


def test_grounding_dino_detector_handles_empty_results():
    processor = _FakeProcessor([
        {
            "scores": torch.tensor([]),
            "boxes": torch.empty((0, 4)),
            "text_labels": [],
        }
    ])
    detector = GroundingDinoDetector(device="cpu")
    detector._processor = processor
    detector._model = _FakeModel()

    image = Image.new("RGB", (100, 100))
    assert detector.detect(image) == []
