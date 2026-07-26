"""Tests for config module."""

import pytest

from chatmix_trainer.config import DataRecord, IndexBackend, TrainConfig


def test_train_config_defaults():
    """Test default configuration values."""
    config = TrainConfig()
    assert config.embedding_model == "BAAI/bge-small-en-v1.5"
    assert config.chunk_size == 512
    assert config.chunk_overlap == 50
    assert config.similarity_threshold == 0.3
    assert config.top_k == 3
    assert config.index_backend == IndexBackend.AUTO
    assert config.normalize_embeddings is True
    assert config.case_sensitive is False


def test_train_config_custom():
    """Test custom configuration."""
    config = TrainConfig(
        embedding_model="custom-model",
        chunk_size=1024,
        top_k=5,
        similarity_threshold=0.5,
    )
    assert config.embedding_model == "custom-model"
    assert config.chunk_size == 1024
    assert config.top_k == 5
    assert config.similarity_threshold == 0.5


def test_data_record_text_only():
    """Test DataRecord with text field."""
    record = DataRecord(id="1", text="Hello world")
    assert record.get_content() == "Hello world"


def test_data_record_question_answer():
    """Test DataRecord with question and answer."""
    record = DataRecord(
        id="2",
        question="What is 2+2?",
        answer="4",
    )
    assert record.get_content() == "What is 2+2?\n4"


def test_data_record_question_only():
    """Test DataRecord with question only."""
    record = DataRecord(id="3", question="Why?")
    assert record.get_content() == "Why?"


def test_data_record_answer_only():
    """Test DataRecord with answer only."""
    record = DataRecord(id="4", answer="Because.")
    assert record.get_content() == "Because."


def test_data_record_no_content():
    """Test DataRecord with no content raises error."""
    record = DataRecord(id="5")
    with pytest.raises(ValueError, match="must have"):
        record.get_content()


def test_data_record_with_tags():
    """Test DataRecord with tags."""
    record = DataRecord(
        id="6",
        text="Test",
        tags=["tag1", "tag2"],
    )
    assert record.tags == ["tag1", "tag2"]


def test_data_record_with_metadata():
    """Test DataRecord with metadata."""
    record = DataRecord(
        id="7",
        text="Test",
        metadata={"key": "value"},
    )
    assert record.metadata == {"key": "value"}
