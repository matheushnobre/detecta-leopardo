from io import BytesIO
from pathlib import Path
import uuid

from PIL import Image, ImageOps, UnidentifiedImageError

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_DIR = BACKEND_ROOT / "storage" / "leopards"


def decode_image_bytes(image_bytes: bytes) -> Image.Image:
    """Valida e decodifica bytes de imagem em uma imagem PIL RGB com orientação corrigida."""
    if not image_bytes:
        raise ValueError("O arquivo de imagem está vazio.")

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Não foi possível processar a imagem.") from exc


def crop_bounding_box(image: Image.Image, bounding_box: dict[str, float]) -> Image.Image:
    """Recorta a região da bounding box garantindo limites válidos dentro da imagem."""
    width, height = image.size

    left = max(0, min(width, int(round(bounding_box["x1"]))))
    top = max(0, min(height, int(round(bounding_box["y1"]))))
    right = max(0, min(width, int(round(bounding_box["x2"]))))
    bottom = max(0, min(height, int(round(bounding_box["y2"]))))

    if right <= left or bottom <= top:
        raise ValueError("Bounding box inválida para recorte do leopardo.")

    return image.crop((left, top, right, bottom))


def save_leopard_crop(
    crop: Image.Image,
    leopard_id: uuid.UUID,
    image_id: uuid.UUID,
    storage_dir: Path | None = None,
) -> tuple[Path, str]:
    """Salva o recorte do leopardo em disco e retorna (caminho absoluto, caminho relativo POSIX)."""
    base_dir = storage_dir or DEFAULT_STORAGE_DIR
    target_dir = base_dir / str(leopard_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    file_path = target_dir / f"{image_id}.jpg"
    crop.convert("RGB").save(file_path, format="JPEG", quality=95)

    try:
        relative_path = file_path.relative_to(BACKEND_ROOT).as_posix()
    except ValueError:
        relative_path = file_path.as_posix()

    return file_path, relative_path


def remove_file_if_exists(file_path: Path | None) -> None:
    """Remove arquivo salvo em disco e seu diretório se estiver vazio (usado em rollback)."""
    if file_path is None:
        return

    try:
        if file_path.exists():
            file_path.unlink()
        parent = file_path.parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass
