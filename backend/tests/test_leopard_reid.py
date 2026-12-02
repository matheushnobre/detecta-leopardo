from datetime import datetime, timezone
from io import BytesIO
import math
import uuid

from PIL import Image
import pytest
from starlette.datastructures import Headers, UploadFile

from app.models.entities import EMBEDDING_DIMENSION, Leopard, LeopardImage
from app.routes.leopard_router import detect_leopard
from app.schemas.leopard_schema import DetectResponseSchema
from app.services.leopard_service import LeopardService


class _TensorLike:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class FakeBox:
    def __init__(self, class_id: int, confidence: float, xyxy: list[float]) -> None:
        self.cls = [class_id]
        self.conf = [confidence]
        self.xyxy = [_TensorLike(xyxy)]


class FakeResult:
    def __init__(self, boxes: list[FakeBox], names: dict[int, str] | None = None) -> None:
        self.boxes = boxes
        self.names = names or {0: "leopard"}


class FakeYOLO:
    def __init__(self, detections: list[tuple[int, float, list[float]]]) -> None:
        self._detections = detections

    def predict(self, source, conf: float = 0.5, verbose: bool = False):
        boxes = [FakeBox(cid, score, coords) for cid, score, coords in self._detections]
        return [FakeResult(boxes)]


class FakeCropExtractor:
    model_name = "BVRA/MegaDescriptor-T-224"
    model_version = "T-224"

    def __init__(self, vectors_by_call: list[list[float]]) -> None:
        self._vectors = list(vectors_by_call)
        self.calls = 0

    def extract_from_pil(self, image: Image.Image) -> list[float]:
        idx = min(self.calls, len(self._vectors) - 1)
        self.calls += 1
        return self._vectors[idx]


class _FakeExecuteResult:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def all(self) -> list[tuple]:
        return list(self._rows)


class FakeReidDBSession:
    def __init__(
        self,
        records: list[tuple[Leopard, LeopardImage, str, str, list[float]]],
    ) -> None:
        self.records = records
        self.last_sql: str | None = None

    @staticmethod
    def _cosine_distance(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

    def execute(self, statement):
        compiled = statement.compile()
        self.last_sql = str(compiled)

        query_vector = next(
            (
                val
                for val in compiled.params.values()
                if isinstance(val, (list, tuple)) and len(val) == EMBEDDING_DIMENSION
            ),
            None,
        )
        if query_vector is None:
            # pgvector BindParameter pode serializar para string '[...]' no compile()
            str_vec = next(
                (
                    val
                    for val in compiled.params.values()
                    if isinstance(val, str) and val.startswith("[")
                ),
                None,
            )
            if str_vec is not None:
                query_vector = [float(x) for x in str_vec.strip("[]").split(",")]

        model_name = compiled.params.get("model_name_1")
        model_version = compiled.params.get("model_version_1")

        scored = []
        for leopard, leopard_image, rec_model, rec_version, rec_vector in self.records:
            if model_name and rec_model != model_name:
                continue
            if model_version and rec_version != model_version:
                continue
            dist = self._cosine_distance(list(query_vector), rec_vector)
            scored.append((leopard, leopard_image, dist))

        scored.sort(key=lambda row: row[2])
        limit = (
            int(statement._limit_clause.value)
            if statement._limit_clause is not None
            else len(scored)
        )
        return _FakeExecuteResult(scored[:limit])


def make_unit_vector(dominant_index: int, secondary_weight: float = 0.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSION
    vec[dominant_index] = 1.0
    if secondary_weight != 0.0:
        vec[(dominant_index + 1) % EMBEDDING_DIMENSION] = secondary_weight
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def make_png_bytes(width: int = 200, height: int = 150) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(180, 140, 80)).save(buf, format="PNG")
    return buf.getvalue()


def make_upload_file(content: bytes, filename: str = "leopardo.png") -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": "image/png"}),
    )


def make_db_records():
    now = datetime.now(timezone.utc)
    leo_1_id = uuid.uuid4()
    leo_1 = Leopard(
        id=leo_1_id,
        code="LEO-001",
        name="Manchas",
        species="Panthera pardus",
        created_at=now,
    )
    img_1a = LeopardImage(
        id=uuid.uuid4(),
        leopard_id=leo_1_id,
        image_path=f"storage/leopards/{leo_1_id}/a.jpg",
        created_at=now,
    )
    img_1b = LeopardImage(
        id=uuid.uuid4(),
        leopard_id=leo_1_id,
        image_path=f"storage/leopards/{leo_1_id}/b.jpg",
        created_at=now,
    )

    leo_2_id = uuid.uuid4()
    leo_2 = Leopard(
        id=leo_2_id,
        code="LEO-002",
        name="Sombra",
        species="Panthera pardus",
        created_at=now,
    )
    img_2 = LeopardImage(
        id=uuid.uuid4(),
        leopard_id=leo_2_id,
        image_path=f"storage/leopards/{leo_2_id}/c.jpg",
        created_at=now,
    )

    return [
        (leo_1, img_1a, "BVRA/MegaDescriptor-T-224", "T-224", make_unit_vector(0, 0.4)),
        (leo_1, img_1b, "BVRA/MegaDescriptor-T-224", "T-224", make_unit_vector(0, 0.05)),
        (leo_2, img_2, "BVRA/MegaDescriptor-T-224", "T-224", make_unit_vector(1)),
        # Modelo antigo deve ser ignorado na consulta
        (leo_2, img_2, "Outra/Versao", "v0", make_unit_vector(0)),
    ]


def test_detect_reid_matches_best_leopard_and_deduplicates_candidates():
    query_vec = make_unit_vector(0)
    service = LeopardService(
        detector=FakeYOLO([(0, 0.94, [10.0, 10.0, 110.0, 110.0])]),
        reid_extractor=FakeCropExtractor([query_vec]),
    )
    db = FakeReidDBSession(make_db_records())

    result = detect_leopard(
        image=make_upload_file(make_png_bytes()),
        threshold=0.65,
        top_k=3,
        db=db,
        service=service,
    )
    payload = DetectResponseSchema.model_validate(result).model_dump(mode="json")

    assert len(payload["detections"]) == 1
    reid = payload["detections"][0]["reid"]
    assert reid["matched"] is True
    assert reid["threshold"] == pytest.approx(0.65)
    assert reid["leopard"]["code"] == "LEO-001"
    assert reid["matched_image_path"].endswith("/b.jpg")
    assert reid["similarity"] > 0.99
    assert [c["leopard"]["code"] for c in reid["candidates"]] == ["LEO-001", "LEO-002"]
    assert "<=>" in db.last_sql


def test_detect_reid_unmatched_below_threshold_still_returns_candidates():
    # Vetor com similaridade ~0.5 com LEO-001 e LEO-002 (< 0.85)
    ambiguous_vec = make_unit_vector(5)
    service = LeopardService(
        detector=FakeYOLO([(0, 0.90, [10.0, 10.0, 110.0, 110.0])]),
        reid_extractor=FakeCropExtractor([ambiguous_vec]),
    )
    db = FakeReidDBSession(make_db_records())

    result = detect_leopard(
        image=make_upload_file(make_png_bytes()),
        threshold=0.65,
        top_k=3,
        db=db,
        service=service,
    )
    payload = DetectResponseSchema.model_validate(result).model_dump(mode="json")

    reid = payload["detections"][0]["reid"]
    assert reid["matched"] is False
    assert reid["leopard"] is None
    assert reid["matched_image_path"] is None
    assert reid["similarity"] == pytest.approx(0.0)
    assert len(reid["candidates"]) == 2


def test_detect_reid_multiple_detections_and_empty_db():
    detector = FakeYOLO([
        (0, 0.95, [10.0, 10.0, 80.0, 80.0]),
        (0, 0.88, [90.0, 20.0, 170.0, 120.0]),
    ])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeCropExtractor([make_unit_vector(0), make_unit_vector(1)]),
    )
    db = FakeReidDBSession(make_db_records())

    result = detect_leopard(
        image=make_upload_file(make_png_bytes()),
        threshold=0.65,
        top_k=3,
        db=db,
        service=service,
    )
    payload = DetectResponseSchema.model_validate(result).model_dump(mode="json")

    assert [d["reid"]["leopard"]["code"] for d in payload["detections"]] == [
        "LEO-001",
        "LEO-002",
    ]

    empty_db = FakeReidDBSession([])
    empty_result = detect_leopard(
        image=make_upload_file(make_png_bytes()),
        threshold=0.65,
        top_k=3,
        db=empty_db,
        service=service,
    )
    empty_payload = DetectResponseSchema.model_validate(empty_result).model_dump(mode="json")
    assert empty_payload["detections"][0]["reid"] == {
        "matched": False,
        "threshold": 0.65,
        "leopard": None,
        "similarity": None,
        "matched_image_path": None,
        "candidates": [],
    }
