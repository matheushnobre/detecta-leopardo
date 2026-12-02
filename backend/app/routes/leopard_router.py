from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.leopard_schema import (
    DetectResponseSchema,
    LeopardListResponseSchema,
    LeopardRegisterResponseSchema,
)
from app.services.leopard_service import (
    DEFAULT_REID_SIMILARITY_THRESHOLD,
    DEFAULT_REID_TOP_K,
    LeopardAlreadyExistsError,
    LeopardNotFoundError,
    LeopardService,
)

leopard_router = APIRouter(prefix="/leopard", tags=["leopard"])
leopard_service = LeopardService()


def get_leopard_service() -> LeopardService:
    return leopard_service


def _read_validated_image(image: UploadFile) -> bytes:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="O arquivo enviado precisa ser uma imagem.",
        )

    image_bytes = image.file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="O arquivo de imagem está vazio.",
        )

    return image_bytes


@leopard_router.get("", response_model=LeopardListResponseSchema)
def list_leopards(
    search: str | None = Query(default=None, max_length=100),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    service: LeopardService = Depends(get_leopard_service),
):
    try:
        return service.list_leopards(
            db=db,
            search=search,
            limit=limit,
            offset=offset,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@leopard_router.post("/detect", response_model=DetectResponseSchema)
def detect_leopard(
    image: UploadFile = File(...),
    threshold: float = Query(default=DEFAULT_REID_SIMILARITY_THRESHOLD, ge=0.0, le=1.0),
    top_k: int = Query(default=DEFAULT_REID_TOP_K, ge=1, le=10),
    db: Session | None = Depends(get_db),
    service: LeopardService = Depends(get_leopard_service),
):
    image_bytes = _read_validated_image(image)
    active_db = db if hasattr(db, "execute") else None
    threshold_value = (
        float(threshold)
        if isinstance(threshold, (int, float))
        else DEFAULT_REID_SIMILARITY_THRESHOLD
    )
    top_k_value = int(top_k) if isinstance(top_k, int) else DEFAULT_REID_TOP_K

    try:
        results = service.detect(
            image_bytes,
            db=active_db,
            threshold=threshold_value,
            top_k=top_k_value,
        )
        return {
            "filename": image.filename,
            "detections": results,
        }
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@leopard_router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=LeopardRegisterResponseSchema,
)
def register_leopard(
    code: str = Form(...),
    name: str | None = Form(default=None),
    species: str = Form(default="Panthera pardus"),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: LeopardService = Depends(get_leopard_service),
):
    image_bytes = _read_validated_image(image)

    try:
        return service.register_leopard(
            db=db,
            code=code,
            name=name,
            species=species,
            image_bytes=image_bytes,
        )
    except LeopardAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@leopard_router.post(
    "/{code}/images",
    status_code=status.HTTP_201_CREATED,
    response_model=LeopardRegisterResponseSchema,
)
def add_leopard_image(
    code: str,
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: LeopardService = Depends(get_leopard_service),
):
    image_bytes = _read_validated_image(image)

    try:
        return service.add_leopard_image(
            db=db,
            code=code,
            image_bytes=image_bytes,
        )
    except LeopardNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
