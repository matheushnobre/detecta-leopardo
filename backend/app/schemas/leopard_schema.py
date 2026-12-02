from datetime import datetime
import uuid

from pydantic import BaseModel, ConfigDict, Field


class BoundingBoxSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class LeopardSummarySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    code: str
    name: str | None
    species: str
    created_at: datetime | None = None


class ReidCandidateSchema(BaseModel):
    leopard: LeopardSummarySchema
    similarity: float
    image_path: str


class ReidResultSchema(BaseModel):
    matched: bool
    threshold: float
    leopard: LeopardSummarySchema | None = None
    similarity: float | None = None
    matched_image_path: str | None = None
    candidates: list[ReidCandidateSchema] = Field(default_factory=list)


class DetectionSchema(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBoxSchema
    reid: ReidResultSchema | None = None


class DetectResponseSchema(BaseModel):
    filename: str | None
    detections: list[DetectionSchema]


class LeopardImageSummarySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    leopard_id: uuid.UUID
    image_path: str
    created_at: datetime | None = None


class EmbeddingSummarySchema(BaseModel):
    id: uuid.UUID
    image_id: uuid.UUID
    model_name: str
    model_version: str
    dimension: int
    created_at: datetime | None = None


class LeopardRegisterResponseSchema(BaseModel):
    leopard: LeopardSummarySchema
    image: LeopardImageSummarySchema
    embedding: EmbeddingSummarySchema
    detection: DetectionSchema


class LeopardListItemSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    code: str
    name: str | None
    species: str
    created_at: datetime | None = None
    image_count: int
    images: list[LeopardImageSummarySchema] = Field(default_factory=list)


class LeopardListResponseSchema(BaseModel):
    total: int
    items: list[LeopardListItemSchema]
