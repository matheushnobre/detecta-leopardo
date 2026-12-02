import os
import uuid

from dotenv import load_dotenv
from sqlalchemy import (
    String,
    ForeignKey,
    DateTime,
    UniqueConstraint,
    func
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import Uuid

from pgvector.sqlalchemy import Vector

from app.database.connection import Base

load_dotenv()

EMBEDDING_DIMENSION = int(os.environ["EMBEDDING_DIMENSION"])


class Leopard(Base):
    __tablename__ = "leopards"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4
    )

    code: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False
    )

    name: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    species: Mapped[str] = mapped_column(
        String(100),
        default="Panthera pardus"
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    images: Mapped[list["LeopardImage"]] = relationship(
        back_populates="leopard",
        cascade="all, delete-orphan"
    )


class LeopardImage(Base):
    __tablename__ = "leopard_images"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4
    )

    leopard_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("leopards.id"),
        nullable=False
    )

    image_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    leopard: Mapped["Leopard"] = relationship(
        back_populates="images"
    )

    embeddings: Mapped[list["Embedding"]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan"
    )


class Embedding(Base):
    __tablename__ = "embeddings"

    __table_args__ = (
        UniqueConstraint(
            "image_id",
            "model_name",
            "model_version"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4
    )

    image_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("leopard_images.id"),
        nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    vector = mapped_column(
        Vector(EMBEDDING_DIMENSION),
        nullable=False
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    image: Mapped["LeopardImage"] = relationship(
        back_populates="embeddings"
    )