from pathlib import Path
import uuid

from PIL import Image
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload
from ultralytics import YOLO

from app.models.entities import EMBEDDING_DIMENSION, Embedding, Leopard, LeopardImage
from app.reid.megadescriptor import MegaDescriptorExtractor
from app.utils.load_image import (
    crop_bounding_box,
    decode_image_bytes,
    remove_file_if_exists,
    save_leopard_crop,
)


class LeopardAlreadyExistsError(Exception):
    """Lançada quando já existe um leopardo cadastrado com o mesmo código."""


class LeopardNotFoundError(Exception):
    """Lançada quando o leopardo informado não é encontrado no banco."""


DEFAULT_REID_SIMILARITY_THRESHOLD = 0.65
DEFAULT_REID_TOP_K = 3


class LeopardService:
    def __init__(
        self,
        detector: YOLO | None = None,
        reid_extractor: MegaDescriptorExtractor | None = None,
        storage_dir: Path | None = None,
    ) -> None:
        if detector is None:
            base_dir = Path(__file__).resolve().parents[2]
            model_path = base_dir / "models" / "model.pt"
            detector = YOLO(str(model_path))

        self.model = detector
        self.reid_extractor = reid_extractor or MegaDescriptorExtractor()
        self.storage_dir = storage_dir

    def _detect_pil(self, image: Image.Image) -> list[dict]:
        results = self.model.predict(
            source=image,
            conf=0.5,
            verbose=False,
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
                        "y2": y2,
                    },
                })

        return detections

    def _extract_validated_embedding(
        self,
        image: Image.Image,
        bounding_box: dict[str, float],
    ) -> tuple[Image.Image, list[float]]:
        crop = crop_bounding_box(image, bounding_box)
        vector = self.reid_extractor.extract_from_pil(crop)

        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Dimensão de embedding inválida: esperado {EMBEDDING_DIMENSION}, "
                f"recebido {len(vector)}."
            )

        return crop, vector

    def _identify_detection(
        self,
        db: Session,
        image: Image.Image,
        detection: dict,
        threshold: float,
        top_k: int,
    ) -> dict | None:
        try:
            crop = crop_bounding_box(image, detection["bounding_box"])
        except ValueError:
            return None

        vector = self.reid_extractor.extract_from_pil(crop)
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Dimensão de embedding inválida: esperado {EMBEDDING_DIMENSION}, "
                f"recebido {len(vector)}."
            )

        distance_expr = Embedding.vector.cosine_distance(vector).label("distance")
        candidate_fetch_limit = max(top_k * 5, 20)
        stmt = (
            select(Leopard, LeopardImage, distance_expr)
            .join(LeopardImage, LeopardImage.id == Embedding.image_id)
            .join(Leopard, Leopard.id == LeopardImage.leopard_id)
            .where(
                Embedding.model_name == self.reid_extractor.model_name,
                Embedding.model_version == self.reid_extractor.model_version,
            )
            .order_by(distance_expr.asc())
            .limit(candidate_fetch_limit)
        )
        rows = db.execute(stmt).all()

        candidates = []
        seen_leopard_ids: set[uuid.UUID] = set()

        for leopard, leopard_image, distance in rows:
            if leopard.id in seen_leopard_ids:
                continue
            seen_leopard_ids.add(leopard.id)

            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            candidates.append({
                "leopard": leopard,
                "similarity": similarity,
                "image_path": leopard_image.image_path,
            })

            if len(candidates) >= top_k:
                break

        best = candidates[0] if candidates else None
        matched = best is not None and best["similarity"] >= threshold

        return {
            "matched": matched,
            "threshold": threshold,
            "leopard": best["leopard"] if matched else None,
            "similarity": best["similarity"] if best else None,
            "matched_image_path": best["image_path"] if matched else None,
            "candidates": candidates,
        }

    def detect(
        self,
        image_bytes: bytes,
        db: Session | None = None,
        threshold: float = DEFAULT_REID_SIMILARITY_THRESHOLD,
        top_k: int = DEFAULT_REID_TOP_K,
    ) -> list[dict]:
        image = decode_image_bytes(image_bytes)
        detections = self._detect_pil(image)

        for detection in detections:
            if db is not None:
                detection["reid"] = self._identify_detection(
                    db=db,
                    image=image,
                    detection=detection,
                    threshold=threshold,
                    top_k=top_k,
                )
            else:
                detection["reid"] = None

        return detections

    def _detect_single_leopard(self, image: Image.Image) -> dict:
        detections = self._detect_pil(image)

        if not detections:
            raise ValueError("Nenhum leopardo foi detectado na imagem.")

        if len(detections) > 1:
            raise ValueError(
                f"Foram detectados {len(detections)} leopardos na imagem. "
                "Envie uma imagem contendo apenas um leopardo."
            )

        return detections[0]

    def _prepare_leopard_embedding(
        self,
        image_bytes: bytes,
    ) -> tuple[dict, Image.Image, list[float]]:
        image = decode_image_bytes(image_bytes)
        detection = self._detect_single_leopard(image)
        crop, vector = self._extract_validated_embedding(
            image, detection["bounding_box"]
        )

        return detection, crop, vector

    def _persist_image_and_embedding(
        self,
        db: Session,
        leopard: Leopard,
        crop: Image.Image,
        vector: list[float],
        is_new_leopard: bool,
    ) -> dict:
        image_id = uuid.uuid4()
        saved_path: Path | None = None

        try:
            saved_path, relative_path = save_leopard_crop(
                crop=crop,
                leopard_id=leopard.id,
                image_id=image_id,
                storage_dir=self.storage_dir,
            )

            embedding = Embedding(
                image_id=image_id,
                model_name=self.reid_extractor.model_name,
                model_version=self.reid_extractor.model_version,
                vector=vector,
            )
            leopard_image = LeopardImage(
                id=image_id,
                leopard_id=leopard.id,
                image_path=relative_path,
                embeddings=[embedding],
            )

            if is_new_leopard:
                leopard.images.append(leopard_image)
                db.add(leopard)
            else:
                db.add(leopard_image)

            db.commit()
            db.refresh(leopard)
            db.refresh(leopard_image)
            db.refresh(embedding)

            return {
                "leopard": leopard,
                "image": leopard_image,
                "embedding": {
                    "id": embedding.id,
                    "image_id": embedding.image_id,
                    "model_name": embedding.model_name,
                    "model_version": embedding.model_version,
                    "dimension": len(vector),
                    "created_at": embedding.created_at,
                },
            }

        except IntegrityError as exc:
            db.rollback()
            remove_file_if_exists(saved_path)
            if is_new_leopard:
                raise LeopardAlreadyExistsError(
                    f"Já existe um leopardo cadastrado com o código '{leopard.code}'."
                ) from exc
            raise

        except Exception:
            db.rollback()
            remove_file_if_exists(saved_path)
            raise

    @staticmethod
    def _normalize_code(code: str) -> str:
        normalized = code.strip()
        if not normalized:
            raise ValueError("O código do leopardo não pode ser vazio.")
        if len(normalized) > 50:
            raise ValueError("O código do leopardo deve ter no máximo 50 caracteres.")
        return normalized

    def register_leopard(
        self,
        db: Session,
        code: str,
        image_bytes: bytes,
        name: str | None = None,
        species: str = "Panthera pardus",
    ) -> dict:
        normalized_code = self._normalize_code(code)
        clean_name = name.strip() if name and name.strip() else None
        clean_species = species.strip() if species and species.strip() else "Panthera pardus"

        if clean_name and len(clean_name) > 100:
            raise ValueError("O nome do leopardo deve ter no máximo 100 caracteres.")
        if len(clean_species) > 100:
            raise ValueError("A espécie deve ter no máximo 100 caracteres.")

        existing = db.scalar(
            select(Leopard).where(Leopard.code == normalized_code)
        )
        if existing is not None:
            raise LeopardAlreadyExistsError(
                f"Já existe um leopardo cadastrado com o código '{normalized_code}'."
            )

        detection, crop, vector = self._prepare_leopard_embedding(image_bytes)

        leopard = Leopard(
            id=uuid.uuid4(),
            code=normalized_code,
            name=clean_name,
            species=clean_species,
        )

        persisted = self._persist_image_and_embedding(
            db=db,
            leopard=leopard,
            crop=crop,
            vector=vector,
            is_new_leopard=True,
        )
        persisted["detection"] = detection
        return persisted

    def list_leopards(
        self,
        db: Session,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        filters = []
        clean_search = search.strip() if search and search.strip() else None
        if clean_search:
            pattern = f"%{clean_search}%"
            filters.append(
                or_(
                    Leopard.code.ilike(pattern),
                    Leopard.name.ilike(pattern),
                    Leopard.species.ilike(pattern),
                )
            )

        count_stmt = select(func.count(Leopard.id))
        list_stmt = (
            select(Leopard)
            .options(selectinload(Leopard.images))
            .order_by(Leopard.created_at.desc(), Leopard.code.asc())
            .offset(offset)
            .limit(limit)
        )
        if filters:
            count_stmt = count_stmt.where(*filters)
            list_stmt = list_stmt.where(*filters)

        total = db.scalar(count_stmt) or 0
        leopards = list(db.scalars(list_stmt).all())

        items = [
            {
                "id": leopard.id,
                "code": leopard.code,
                "name": leopard.name,
                "species": leopard.species,
                "created_at": leopard.created_at,
                "image_count": len(leopard.images),
                "images": sorted(
                    leopard.images,
                    key=lambda img: img.created_at.timestamp() if img.created_at else 0.0,
                    reverse=True,
                ),
            }
            for leopard in leopards
        ]

        return {
            "total": total,
            "items": items,
        }

    def add_leopard_image(
        self,
        db: Session,
        code: str,
        image_bytes: bytes,
    ) -> dict:
        normalized_code = self._normalize_code(code)

        leopard = db.scalar(
            select(Leopard).where(Leopard.code == normalized_code)
        )
        if leopard is None:
            raise LeopardNotFoundError(
                f"Leopardo com código '{normalized_code}' não encontrado."
            )

        detection, crop, vector = self._prepare_leopard_embedding(image_bytes)

        persisted = self._persist_image_and_embedding(
            db=db,
            leopard=leopard,
            crop=crop,
            vector=vector,
            is_new_leopard=False,
        )
        persisted["detection"] = detection
        return persisted

    def list_leopards(
        self,
        db: Session,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        filters = []
        clean_search = search.strip() if search and search.strip() else None
        if clean_search:
            pattern = f"%{clean_search}%"
            filters.append(
                or_(
                    Leopard.code.ilike(pattern),
                    Leopard.name.ilike(pattern),
                    Leopard.species.ilike(pattern),
                )
            )

        count_stmt = select(func.count(Leopard.id))
        list_stmt = (
            select(Leopard)
            .options(selectinload(Leopard.images))
            .order_by(Leopard.created_at.desc(), Leopard.code.asc())
            .offset(offset)
            .limit(limit)
        )
        if filters:
            count_stmt = count_stmt.where(*filters)
            list_stmt = list_stmt.where(*filters)

        total = db.scalar(count_stmt) or 0
        leopards = list(db.scalars(list_stmt).all())

        items = [
            {
                "id": leopard.id,
                "code": leopard.code,
                "name": leopard.name,
                "species": leopard.species,
                "created_at": leopard.created_at,
                "image_count": len(leopard.images),
                "images": sorted(
                    leopard.images,
                    key=lambda img: img.created_at.timestamp() if img.created_at else 0.0,
                    reverse=True,
                ),
            }
            for leopard in leopards
        ]

        return {
            "total": total,
            "items": items,
        }
