"""Core training logic for chatbot models."""

import hashlib
import json
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from pydantic import BaseModel, Field

from chatmix_trainer.config import DataRecord, IndexBackend, TrainConfig


class TrainResult(BaseModel):
    """Result of a training run.

    Attributes:
        artifact_path: Path to the trained artifact file
        record_count: Number of records processed
        embedding_model: Name of the embedding model used
        checksum: SHA256 checksum of the artifact
        timestamp: ISO timestamp of when training completed
        elapsed_seconds: Training duration in seconds
        config: Configuration used for training
    """

    artifact_path: str = Field(description="Path to artifact file")
    record_count: int = Field(description="Number of records")
    embedding_model: str = Field(description="Embedding model name")
    checksum: str = Field(description="SHA256 checksum")
    timestamp: str = Field(description="ISO timestamp")
    elapsed_seconds: float = Field(description="Training duration")
    config: TrainConfig = Field(description="Training config")


class Trainer:
    """Train a retrieval-based chatbot model."""

    def __init__(self, config: Optional[TrainConfig] = None) -> None:
        """Initialize trainer.

        Args:
            config: Training configuration (uses defaults if not provided)
        """
        self.config = config or TrainConfig()
        self._embedding_model: Optional[object] = None

    def _get_embedding_model(self) -> object:
        """Lazy-load the embedding model."""
        if self._embedding_model is None:
            from fastembed import TextEmbedding

            self._embedding_model = TextEmbedding(model_name=self.config.embedding_model)
        return self._embedding_model

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        if self.config.chunk_size <= 0 or len(text) <= self.config.chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.config.chunk_size
            chunks.append(text[start:end])
            start = end - self.config.chunk_overlap
            if start >= len(text):
                break

        return chunks

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for embedding.

        Args:
            text: Raw text

        Returns:
            Preprocessed text
        """
        if not self.config.case_sensitive:
            text = text.lower()
        # Basic cleanup
        text = " ".join(text.split())
        return text

    def train(
        self,
        data: list[dict[str, object]],
        output_path: str = "chatbot.artifact",
        on_complete: Optional[Callable[[TrainResult], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> TrainResult:
        """Train a chatbot model from structured data.

        Args:
            data: List of training records (dicts with id, text/question/answer, etc)
            output_path: Where to save the trained artifact
            on_complete: Callback invoked when training completes
            on_progress: Callback invoked during training (done, total)

        Returns:
            TrainResult with artifact path and metadata

        Raises:
            ValueError: If data is invalid
        """
        start_time = time.time()

        # Validate and parse records
        records = [DataRecord(**record) for record in data]
        if not records:
            raise ValueError("Training data cannot be empty")

        # Prepare texts for embedding
        all_texts: list[str] = []
        record_map: list[tuple[int, int]] = []  # (record_idx, chunk_idx)

        for i, record in enumerate(records):
            content = self._preprocess_text(record.get_content())
            chunks = self._chunk_text(content)
            for chunk_idx, chunk in enumerate(chunks):
                all_texts.append(chunk)
                record_map.append((i, chunk_idx))

            if on_progress:
                on_progress(i + 1, len(records))

        # Generate embeddings
        model = self._get_embedding_model()
        embeddings_list = list(model.embed(all_texts))
        embeddings = np.array(embeddings_list, dtype=np.float32)

        # Normalize if configured
        if self.config.normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-10)

        # Save artifact
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        self._save_artifact(
            output_path_obj,
            embeddings,
            records,
            record_map,
        )

        # Compute checksum
        checksum = self._compute_checksum(output_path_obj)

        # Build result
        result = TrainResult(
            artifact_path=str(output_path_obj.absolute()),
            record_count=len(records),
            embedding_model=self.config.embedding_model,
            checksum=checksum,
            timestamp=datetime.utcnow().isoformat() + "Z",
            elapsed_seconds=time.time() - start_time,
            config=self.config,
        )

        if on_complete:
            on_complete(result)

        return result

    def _save_artifact(
        self,
        path: Path,
        embeddings: np.ndarray,
        records: list[DataRecord],
        record_map: list[tuple[int, int]],
    ) -> None:
        """Save trained model as a portable artifact.

        Args:
            path: Output file path
            embeddings: Embedding matrix
            records: Training records
            record_map: Mapping from embedding index to (record_idx, chunk_idx)
        """
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            # Save embeddings as npz
            import io

            buffer = io.BytesIO()
            np.savez_compressed(buffer, embeddings=embeddings)
            zf.writestr("embeddings.npz", buffer.getvalue())

            # Save records as JSON
            records_data = [r.model_dump() for r in records]
            zf.writestr("records.json", json.dumps(records_data, indent=2))

            # Save record map
            zf.writestr("record_map.json", json.dumps(record_map))

            # Save config
            zf.writestr("config.json", self.config.model_dump_json(indent=2))

            # Save metadata
            metadata = {
                "version": "1.0.0",
                "created_at": datetime.utcnow().isoformat() + "Z",
                "record_count": len(records),
                "embedding_count": len(embeddings),
                "embedding_dim": embeddings.shape[1],
            }
            zf.writestr("metadata.json", json.dumps(metadata, indent=2))

    def _compute_checksum(self, path: Path) -> str:
        """Compute SHA256 checksum of artifact file.

        Args:
            path: File path

        Returns:
            Hex checksum
        """
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
