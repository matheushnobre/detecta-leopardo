from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.leopard_schema import DetectResponseSchema, LeopardRegisterResponseSchema
from app.services.leopard_service import (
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


@leopard_router.post("/detect", response_model=DetectResponseSchema)
def detect_leopard(
    image: UploadFile = File(...),
    service: LeopardService = Depends(get_leopard_service),
):
    image_bytes = _read_validated_image(image)

    try:
        results = service.detect(image_bytes)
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
