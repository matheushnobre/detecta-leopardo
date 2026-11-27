from fastapi import APIRouter, File, HTTPException, UploadFile
from app.services.leopard_service import LeopardService

leopard_router = APIRouter(prefix='/leopard', tags=['leopard'])
leopard_service = LeopardService()

@leopard_router.post("/detect")
def detect_leopard(image: UploadFile = File(...)):
    print('image: ', image)
    # Valida o tipo de arquivo
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="O arquivo enviado precisa ser uma imagem."
        )

    try:
        image_bytes = image.file.read()
        results = leopard_service.detect(image_bytes)

        return {
            "filename": image.filename,
            "detections": results
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))