from datetime import datetime, timedelta, timezone
import uuid

from fastapi import HTTPException
import pytest

from app.main import app
from app.models.entities import Leopard, LeopardImage
from app.routes.leopard_router import list_leopards
from app.schemas.leopard_schema import LeopardListResponseSchema
from app.services.leopard_service import LeopardService


class FakeYOLO:
    def predict(self, source, conf: float = 0.5, verbose: bool = False):
        return []


class FakeExtractor:
    model_name = "BVRA/MegaDescriptor-T-224"
    model_version = "T-224"

    def extract_from_pil(self, image):
        return []


class _FakeScalarsResult:
    def __init__(self, items: list[Leopard]) -> None:
        self._items = items

    def all(self) -> list[Leopard]:
        return list(self._items)


class FakeListDBSession:
    def __init__(self, leopards: list[Leopard], fail: Exception | None = None) -> None:
        self.leopards = leopards
        self.fail = fail
        self.last_count_sql: str | None = None
        self.last_list_sql: str | None = None

    def _apply_search(self, items: list[Leopard], params: dict) -> list[Leopard]:
        pattern = next(
            (val for key, val in params.items() if isinstance(val, str) and "%" in val),
            None,
        )
        if not pattern:
            return list(items)

        term = pattern.strip("%").lower()
        return [
            item
            for item in items
            if term in item.code.lower()
            or (item.name and term in item.name.lower())
            or term in item.species.lower()
        ]

    def scalar(self, statement):
        if self.fail is not None:
            raise self.fail
        compiled = statement.compile()
        self.last_count_sql = str(compiled)
        filtered = self._apply_search(self.leopards, compiled.params)
        return len(filtered)

    def scalars(self, statement):
        if self.fail is not None:
            raise self.fail
        compiled = statement.compile()
        self.last_list_sql = str(compiled)
        filtered = self._apply_search(self.leopards, compiled.params)
        ordered = sorted(
            filtered,
            key=lambda leo: (
                -(leo.created_at.timestamp() if leo.created_at else 0.0),
                leo.code,
            ),
        )

        limit = (
            int(statement._limit_clause.value)
            if statement._limit_clause is not None
            else None
        )
        offset = (
            int(statement._offset_clause.value)
            if statement._offset_clause is not None
            else 0
        )

        sliced = ordered[offset:] if limit is None else ordered[offset : offset + limit]
        return _FakeScalarsResult(sliced)


def make_sample_leopards() -> list[Leopard]:
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    leo_1_id = uuid.uuid4()
    leo_1 = Leopard(
        id=leo_1_id,
        code="LEO-001",
        name="Manchas",
        species="Panthera pardus",
        created_at=base,
        images=[
            LeopardImage(
                id=uuid.uuid4(),
                leopard_id=leo_1_id,
                image_path=f"storage/leopards/{leo_1_id}/img1.jpg",
                created_at=base,
            ),
            LeopardImage(
                id=uuid.uuid4(),
                leopard_id=leo_1_id,
                image_path=f"storage/leopards/{leo_1_id}/img2.jpg",
                created_at=base + timedelta(hours=2),
            ),
        ],
    )

    leo_2_id = uuid.uuid4()
    leo_2 = Leopard(
        id=leo_2_id,
        code="LEO-002",
        name="Sombra",
        species="Panthera pardus orientalis",
        created_at=base + timedelta(days=1),
        images=[
            LeopardImage(
                id=uuid.uuid4(),
                leopard_id=leo_2_id,
                image_path=f"storage/leopards/{leo_2_id}/img3.jpg",
                created_at=base + timedelta(days=1),
            ),
        ],
    )

    leo_3_id = uuid.uuid4()
    leo_3 = Leopard(
        id=leo_3_id,
        code="LEO-003",
        name=None,
        species="Panthera pardus",
        created_at=base + timedelta(days=2),
        images=[],
    )

    return [leo_1, leo_2, leo_3]


def test_openapi_list_route_registered():
    schema = app.openapi()
    paths = schema["paths"]

    assert "/leopard" in paths
    assert "get" in paths["/leopard"]


def test_list_leopards_returns_ordered_items_and_images():
    service = LeopardService(detector=FakeYOLO(), reid_extractor=FakeExtractor())
    db = FakeListDBSession(make_sample_leopards())

    result = list_leopards(search=None, limit=50, offset=0, db=db, service=service)
    payload = LeopardListResponseSchema.model_validate(result).model_dump(mode="json")

    assert payload["total"] == 3
    assert [item["code"] for item in payload["items"]] == ["LEO-003", "LEO-002", "LEO-001"]
    assert payload["items"][0]["image_count"] == 0
    assert payload["items"][2]["image_count"] == 2
    assert payload["items"][2]["images"][0]["image_path"].endswith("img2.jpg")


def test_list_leopards_search_and_pagination():
    service = LeopardService(detector=FakeYOLO(), reid_extractor=FakeExtractor())
    db = FakeListDBSession(make_sample_leopards())

    searched = list_leopards(
        search="  orientalis ",
        limit=50,
        offset=0,
        db=db,
        service=service,
    )
    searched_payload = LeopardListResponseSchema.model_validate(searched).model_dump(mode="json")
    assert searched_payload["total"] == 1
    assert searched_payload["items"][0]["code"] == "LEO-002"
    assert "like" in db.last_list_sql.lower()

    paged = list_leopards(search=None, limit=1, offset=1, db=db, service=service)
    paged_payload = LeopardListResponseSchema.model_validate(paged).model_dump(mode="json")
    assert paged_payload["total"] == 3
    assert len(paged_payload["items"]) == 1
    assert paged_payload["items"][0]["code"] == "LEO-002"


def test_list_leopards_empty_and_error_handling():
    service = LeopardService(detector=FakeYOLO(), reid_extractor=FakeExtractor())

    empty_db = FakeListDBSession([])
    empty_result = list_leopards(search=None, limit=50, offset=0, db=empty_db, service=service)
    assert empty_result == {"total": 0, "items": []}

    failing_db = FakeListDBSession([], fail=RuntimeError("database offline"))
    with pytest.raises(HTTPException) as exc_info:
        list_leopards(search=None, limit=50, offset=0, db=failing_db, service=service)

    assert exc_info.value.status_code == 500
    assert "database offline" in exc_info.value.detail
