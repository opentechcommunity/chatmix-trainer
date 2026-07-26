"""Chatbot model for retrieval and inference."""

import json
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from chatmix_trainer.config import DataRecord, TrainConfig


class RetrievalMatch(BaseModel):
    """A single retrieval result.

    Attributes:
        record: The matched data record
        score: Similarity score (0.0-1.0, higher is better)
        chunk_index: Which chunk matched (for chunked records)
    """

    record: DataRecord = Field(description="Matched record")
    score: float = Field(description="Similarity score")
    chunk_index: int = Field(default=0, description="Chunk index")

    class Config:
        """Pydantic config."""

        arbitrary_types_allowed = True


class ChatbotModel:
    """A trained chatbot model for retrieval.

    Load from a trained artifact file and use for querying.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        records: list[DataRecord],
        record_map: list[tuple[int, int]],
        config: TrainConfig,
        metadata: dict[str, object],
    ) -> None:
        """Initialize model (use from_file instead).

        Args:
            embeddings: Embedding matrix
            records: Data records
            record_map: Mapping from embedding index to (record_idx, chunk_idx)
            config: Training config
            metadata: Artifact metadata
        """
        self.embeddings = embeddings
        self.records = records
        self.record_map = record_map
        self.config = config
        self.metadata = metadata
        self._embedding_model: Optional[object] = None

    @classmethod
    def from_file(cls, path: str) -> "ChatbotModel":
        """Load a trained model from an artifact file.

        Args:
            path: Path to .artifact file

        Returns:
            Loaded ChatbotModel

        Raises:
            FileNotFoundError: If artifact doesn't exist
            ValueError: If artifact is corrupted
        """
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")

        with zipfile.ZipFile(path_obj, "r") as zf:
            # Load embeddings
            import io

            embeddings_data = zf.read("embeddings.npz")
            embeddings = np.load(io.BytesIO(embeddings_data))["embeddings"]

            # Load records
            records_data = json.loads(zf.read("records.json"))
            records = [DataRecord(**r) for r in records_data]

            # Load record map
            record_map = json.loads(zf.read("record_map.json"))

            # Load config
            config = TrainConfig.model_validate_json(zf.read("config.json"))

            # Load metadata
            metadata = json.loads(zf.read("metadata.json"))

        return cls(
            embeddings=embeddings,
            records=records,
            record_map=record_map,
            config=config,
            metadata=metadata,
        )

    def _get_embedding_model(self) -> object:
        """Lazy-load the embedding model."""
        if self._embedding_model is None:
            from fastembed import TextEmbedding

            self._embedding_model = TextEmbedding(model_name=self.config.embedding_model)
        return self._embedding_model

    def _preprocess_text(self, text: str) -> str:
        """Preprocess query text (must match training preprocessing)."""
        if not self.config.case_sensitive:
            text = text.lower()
        text = " ".join(text.split())
        return text

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> list[RetrievalMatch]:
        """Retrieve relevant records for a query.

        Args:
            query: Query text
            k: Number of results to return (uses config default if None)
            threshold: Minimum similarity threshold (uses config default if None)

        Returns:
            List of RetrievalMatch objects, sorted by score (highest first)
        """
        k = k or self.config.top_k
        threshold = threshold if threshold is not None else self.config.similarity_threshold

        # Preprocess and embed query
        processed_query = self._preprocess_text(query)
        model = self._get_embedding_model()
        query_embedding = next(model.embed([processed_query]))
        query_embedding = np.array(query_embedding, dtype=np.float32)

        # Normalize if configured
        if self.config.normalize_embeddings:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)

        # Compute similarities (cosine similarity via dot product if normalized)
        if self.config.normalize_embeddings:
            similarities = self.embeddings @ query_embedding
        else:
            # Compute cosine similarity manually
            norms = np.linalg.norm(self.embeddings, axis=1)
            query_norm = np.linalg.norm(query_embedding)
            similarities = (self.embeddings @ query_embedding) / (norms * query_norm + 1e-10)

        # Get top-k indices above threshold
        top_indices = np.argsort(similarities)[::-1]
        results: list[RetrievalMatch] = []

        seen_records: set[str] = set()
        for idx in top_indices:
            score = float(similarities[idx])
            if score < threshold:
                break

            record_idx, chunk_idx = self.record_map[idx]
            record = self.records[record_idx]

            # Deduplicate by record ID (return highest-scoring chunk)
            if record.id in seen_records:
                continue
            seen_records.add(record.id)

            results.append(
                RetrievalMatch(
                    record=record,
                    score=score,
                    chunk_index=chunk_idx,
                )
            )

            if len(results) >= k:
                break

        return results
