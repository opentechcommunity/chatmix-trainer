"""Configuration for training chatbot models."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class IndexBackend(str, Enum):
    """Supported index backends."""

    AUTO = "auto"
    NUMPY = "numpy"
    FAISS = "faiss"


class TrainConfig(BaseModel):
    """Configuration for chatbot training.

    Attributes:
        embedding_model: Name of the embedding model to use (fastembed model name)
        chunk_size: Maximum chunk size for splitting long texts (0 = no chunking)
        chunk_overlap: Overlap between chunks in characters
        similarity_threshold: Minimum similarity score to return a match (0.0-1.0)
        top_k: Default number of results to return
        index_backend: Which index backend to use ("auto", "numpy", "faiss")
        normalize_embeddings: Whether to L2-normalize embeddings
        case_sensitive: Whether text matching should be case-sensitive
    """

    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="FastEmbed model name for generating embeddings",
    )
    chunk_size: int = Field(
        default=512,
        ge=0,
        description="Maximum characters per chunk (0 = no chunking)",
    )
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        description="Overlap between chunks",
    )
    similarity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score to return",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        description="Default number of results to return",
    )
    index_backend: IndexBackend = Field(
        default=IndexBackend.AUTO,
        description="Index backend to use",
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="L2-normalize embeddings",
    )
    case_sensitive: bool = Field(
        default=False,
        description="Case-sensitive text matching",
    )

    class Config:
        """Pydantic config."""

        use_enum_values = True


class DataRecord(BaseModel):
    """A single training data record.

    Attributes:
        id: Unique identifier for this record
        text: The text content (OR use question/answer)
        question: Question text (alternative to text)
        answer: Answer text (alternative to text)
        tags: Optional tags for filtering/categorization
        metadata: Additional metadata
    """

    id: str = Field(description="Unique record identifier")
    text: Optional[str] = Field(default=None, description="Text content")
    question: Optional[str] = Field(default=None, description="Question text")
    answer: Optional[str] = Field(default=None, description="Answer text")
    tags: list[str] = Field(default_factory=list, description="Tags")
    metadata: dict[str, str] = Field(default_factory=dict, description="Additional metadata")

    def get_content(self) -> str:
        """Get the searchable content for this record.

        Returns:
            Combined text content for embedding

        Raises:
            ValueError: If neither text nor question/answer is provided
        """
        if self.text:
            return self.text
        if self.question and self.answer:
            return f"{self.question}\n{self.answer}"
        if self.question:
            return self.question
        if self.answer:
            return self.answer
        raise ValueError(f"Record {self.id} must have 'text' or 'question'/'answer'")

    class Config:
        """Pydantic config."""

        extra = "allow"  # Allow additional fields
