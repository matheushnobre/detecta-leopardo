from datetime import datetime, timezone
from io import BytesIO
import math
from pathlib import Path
import uuid

from fastapi import HTTPException
from PIL import Image
import pytest
from sqlalchemy.exc import IntegrityError
from starlette.datastructures import Headers, UploadFile

from app.main import app
from app.models.entities import EMBEDDING_DIMENSION, Leopard, LeopardImage
from app.reid.megadescriptor import MegaDescriptorExtractor
from app.routes.leopard_router import (
    add_leopard_image,
    detect_leopard,
    register_leopard,
)
from app.schemas.leopard_schema import DetectResponseSchema, LeopardRegisterResponseSchema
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


class FakeExtractor:
    model_name = "BVRA/MegaDescriptor-T-224"
    model_version = "T-224"

    def __init__(self, dimension: int = EMBEDDING_DIMENSION) -> None:
        self.dimension = dimension

    def extract_from_pil(self, image: Image.Image) -> list[float]:
        value = 1.0 / math.sqrt(self.dimension)
        return [value] * self.dimension


class FakeDBSession:
    def __init__(self, fail_on_commit: Exception | None = None) -> None:
        self.leopards: dict[str, Leopard] = {}
        self.added: list[object] = []
        self.committed = False
        self.rolled_back = False
        self.fail_on_commit = fail_on_commit

    def scalar(self, statement):
        compiled = statement.compile()
        code_value = next(iter(compiled.params.values()))
        return self.leopards.get(code_value)

    def add(self, obj: object) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        if self.fail_on_commit is not None:
            raise self.fail_on_commit

        for obj in self.added:
            if isinstance(obj, Leopard):
                self.leopards[obj.code] = obj
                for img in obj.images:
                    self._assign_ids_and_timestamps(obj, img)
            elif isinstance(obj, LeopardImage):
                leopard = next(
                    (item for item in self.leopards.values() if item.id == obj.leopard_id),
                    None,
                )
                if leopard is not None:
                    self._assign_ids_and_timestamps(leopard, obj)

        self.committed = True

    def _assign_ids_and_timestamps(self, leopard: Leopard, img: LeopardImage) -> None:
        now = datetime.now(timezone.utc)
        if leopard.id is None:
            leopard.id = uuid.uuid4()
        if leopard.created_at is None:
            leopard.created_at = now
        if img.id is None:
            img.id = uuid.uuid4()
        img.leopard_id = leopard.id
        if img.created_at is None:
            img.created_at = now
        for emb in img.embeddings:
            if emb.id is None:
                emb.id = uuid.uuid4()
            emb.image_id = img.id
            if emb.created_at is None:
                emb.created_at = now

    def rollback(self) -> None:
        self.rolled_back = True
        self.added.clear()

    def refresh(self, obj: object) -> None:
        return None


def make_png_bytes(width: int = 200, height: int = 150) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(180, 140, 80)).save(buf, format="PNG")
    return buf.getvalue()


def make_upload_file(
    content: bytes,
    filename: str = "leopardo.png",
    content_type: str = "image/png",
) -> UploadFile:
    return UploadFile(
        file=BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def test_openapi_routes_registered():
    schema = app.openapi()
    paths = schema["paths"]

    assert "/leopard/detect" in paths
    assert "post" in paths["/leopard/detect"]
    assert "/leopard/register" in paths
    assert "post" in paths["/leopard/register"]
    assert "/leopard/{code}/images" in paths
    assert "post" in paths["/leopard/{code}/images"]


def test_register_leopard_success(tmp_path: Path):
    detector = FakeYOLO([(0, 0.91, [20.0, 10.0, 120.0, 110.0])])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()

    result = register_leopard(
        code=" LEO-001 ",
        name=" Pintado ",
        species="Panthera pardus",
        image=make_upload_file(make_png_bytes()),
        db=db,
        service=service,
    )
    payload = LeopardRegisterResponseSchema.model_validate(result).model_dump(mode="json")

    assert payload["leopard"]["code"] == "LEO-001"
    assert payload["leopard"]["name"] == "Pintado"
    assert payload["leopard"]["species"] == "Panthera pardus"
    assert payload["embedding"]["dimension"] == EMBEDDING_DIMENSION
    assert payload["embedding"]["model_name"] == "BVRA/MegaDescriptor-T-224"
    assert payload["embedding"]["model_version"] == "T-224"
    assert payload["detection"]["confidence"] == pytest.approx(0.91)
    assert db.committed is True

    leopard_id = payload["leopard"]["id"]
    image_id = payload["image"]["id"]
    saved_crop = tmp_path / leopard_id / f"{image_id}.jpg"
    assert saved_crop.exists()
    with Image.open(saved_crop) as crop_img:
        assert crop_img.size == (100, 100)


def test_register_leopard_rejects_zero_detections(tmp_path: Path):
    service = LeopardService(
        detector=FakeYOLO([]),
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()

    with pytest.raises(HTTPException) as exc_info:
        register_leopard(
            code="LEO-002",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(make_png_bytes(), filename="empty.png"),
            db=db,
            service=service,
        )

    assert exc_info.value.status_code == 400
    assert "Nenhum leopardo" in exc_info.value.detail
    assert db.committed is False
    assert list(tmp_path.rglob("*")) == []


def test_register_leopard_rejects_multiple_detections(tmp_path: Path):
    detector = FakeYOLO([
        (0, 0.91, [10.0, 10.0, 80.0, 80.0]),
        (0, 0.85, [90.0, 20.0, 160.0, 100.0]),
    ])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()

    with pytest.raises(HTTPException) as exc_info:
        register_leopard(
            code="LEO-003",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(make_png_bytes(), filename="two.png"),
            db=db,
            service=service,
        )

    assert exc_info.value.status_code == 400
    assert "Foram detectados 2 leopardos" in exc_info.value.detail
    assert db.committed is False
    assert list(tmp_path.rglob("*")) == []


def test_register_leopard_rejects_duplicate_code(tmp_path: Path):
    detector = FakeYOLO([(0, 0.91, [20.0, 10.0, 120.0, 110.0])])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()
    db.leopards["LEO-001"] = Leopard(id=uuid.uuid4(), code="LEO-001", name="Existente")

    with pytest.raises(HTTPException) as exc_info:
        register_leopard(
            code="LEO-001",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(make_png_bytes(), filename="dup.png"),
            db=db,
            service=service,
        )

    assert exc_info.value.status_code == 409
    assert "LEO-001" in exc_info.value.detail
    assert list(tmp_path.rglob("*")) == []


def test_register_leopard_cleans_up_crop_on_commit_error(tmp_path: Path):
    detector = FakeYOLO([(0, 0.91, [20.0, 10.0, 120.0, 110.0])])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession(fail_on_commit=IntegrityError("INSERT", {}, Exception("unique")))

    with pytest.raises(HTTPException) as exc_info:
        register_leopard(
            code="LEO-RACE",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(make_png_bytes(), filename="race.png"),
            db=db,
            service=service,
        )

    assert exc_info.value.status_code == 409
    assert db.rolled_back is True
    assert list(tmp_path.rglob("*.jpg")) == []


def test_register_leopard_rejects_invalid_file_and_empty_code(tmp_path: Path):
    service = LeopardService(
        detector=FakeYOLO([]),
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()

    with pytest.raises(HTTPException) as bad_type:
        register_leopard(
            code="LEO-004",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(b"hello", filename="notes.txt", content_type="text/plain"),
            db=db,
            service=service,
        )
    assert bad_type.value.status_code == 400

    with pytest.raises(HTTPException) as empty_code:
        register_leopard(
            code="   ",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(make_png_bytes()),
            db=db,
            service=service,
        )
    assert empty_code.value.status_code == 400

    with pytest.raises(HTTPException) as corrupt_image:
        register_leopard(
            code="LEO-005",
            name=None,
            species="Panthera pardus",
            image=make_upload_file(b"not-an-image"),
            db=db,
            service=service,
        )
    assert corrupt_image.value.status_code == 400


def test_add_leopard_image_success_and_not_found(tmp_path: Path):
    detector = FakeYOLO([(0, 0.88, [10.0, 10.0, 90.0, 90.0])])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()
    existing_leopard = Leopard(
        id=uuid.uuid4(),
        code="LEO-010",
        name="Sombra",
        species="Panthera pardus",
        created_at=datetime.now(timezone.utc),
    )
    db.leopards["LEO-010"] = existing_leopard

    with pytest.raises(HTTPException) as not_found:
        add_leopard_image(
            code="LEO-999",
            image=make_upload_file(make_png_bytes()),
            db=db,
            service=service,
        )
    assert not_found.value.status_code == 404

    result = add_leopard_image(
        code="LEO-010",
        image=make_upload_file(make_png_bytes()),
        db=db,
        service=service,
    )
    payload = LeopardRegisterResponseSchema.model_validate(result).model_dump(mode="json")

    assert payload["leopard"]["id"] == str(existing_leopard.id)
    assert payload["image"]["leopard_id"] == str(existing_leopard.id)
    saved_crop = tmp_path / str(existing_leopard.id) / f"{payload['image']['id']}.jpg"
    assert saved_crop.exists()


def test_detect_endpoint_still_works(tmp_path: Path):
    detector = FakeYOLO([(0, 0.92, [5.0, 5.0, 50.0, 50.0])])
    service = LeopardService(
        detector=detector,
        reid_extractor=FakeExtractor(),
        storage_dir=tmp_path,
    )

    result = detect_leopard(
        image=make_upload_file(make_png_bytes(), filename="sample.png"),
        service=service,
    )
    payload = DetectResponseSchema.model_validate(result).model_dump(mode="json")

    assert payload["filename"] == "sample.png"
    assert len(payload["detections"]) == 1
    assert payload["detections"][0]["class_name"] == "leopard"


def test_real_yolo_and_megadescriptor_pipeline(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    sample_image = Path(__file__).resolve().parents[1] / "app" / "images" / "leopardo.png"
    image_bytes = sample_image.read_bytes()

    service = LeopardService(
        reid_extractor=MegaDescriptorExtractor(),
        storage_dir=tmp_path,
    )
    db = FakeDBSession()

    result = register_leopard(
        code="LEO-REAL-01",
        name="Real",
        species="Panthera pardus",
        image=make_upload_file(image_bytes, filename="leopardo.png"),
        db=db,
        service=service,
    )
    payload = LeopardRegisterResponseSchema.model_validate(result).model_dump(mode="json")

    assert payload["detection"]["class_name"] == "leopard"
    assert payload["detection"]["confidence"] > 0.5
    assert payload["embedding"]["dimension"] == 768

    saved_leopard = db.leopards["LEO-REAL-01"]
    vector = saved_leopard.images[0].embeddings[0].vector
    assert len(vector) == 768
    norm = math.sqrt(sum(v * v for v in vector))
    assert norm == pytest.approx(1.0, abs=1e-4)
