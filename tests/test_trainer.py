"""Tests for trainer module."""

import json
from pathlib import Path

import pytest

from chatmix_trainer import TrainConfig, Trainer


@pytest.fixture
def sample_data():
    """Sample training data."""
    return [
        {
            "id": "1",
            "question": "What is Python?",
            "answer": "Python is a programming language.",
        },
        {
            "id": "2",
            "question": "What is AI?",
            "answer": "AI stands for Artificial Intelligence.",
        },
        {
            "id": "3",
            "text": "Machine learning is a subset of AI.",
            "tags": ["ml", "ai"],
        },
    ]


def test_trainer_basic(tmp_path, sample_data):
    """Test basic training flow."""
    output = tmp_path / "test.artifact"
    
    trainer = Trainer()
    result = trainer.train(sample_data, output_path=str(output))
    
    assert result.record_count == 3
    assert result.artifact_path == str(output.absolute())
    assert output.exists()
    assert result.elapsed_seconds > 0
    assert len(result.checksum) == 64  # SHA256


def test_trainer_with_callback(tmp_path, sample_data):
    """Test training with completion callback."""
    output = tmp_path / "test.artifact"
    callback_called = []
    
    def on_complete(result):
        callback_called.append(result)
    
    trainer = Trainer()
    result = trainer.train(sample_data, output_path=str(output), on_complete=on_complete)
    
    assert len(callback_called) == 1
    assert callback_called[0].artifact_path == result.artifact_path


def test_trainer_with_progress(tmp_path, sample_data):
    """Test training with progress callback."""
    output = tmp_path / "test.artifact"
    progress_calls = []
    
    def on_progress(done, total):
        progress_calls.append((done, total))
    
    trainer = Trainer()
    trainer.train(sample_data, output_path=str(output), on_progress=on_progress)
    
    assert len(progress_calls) > 0
    assert progress_calls[-1] == (3, 3)  # Final call


def test_trainer_empty_data(tmp_path):
    """Test training with empty data raises error."""
    trainer = Trainer()
    with pytest.raises(ValueError, match="cannot be empty"):
        trainer.train([], output_path=str(tmp_path / "test.artifact"))


def test_trainer_invalid_record(tmp_path):
    """Test training with invalid record raises error."""
    trainer = Trainer()
    with pytest.raises(Exception):  # Pydantic validation error
        trainer.train(
            [{"id": "1"}],  # Missing text/question/answer
            output_path=str(tmp_path / "test.artifact"),
        )


def test_trainer_custom_config(tmp_path, sample_data):
    """Test training with custom config."""
    config = TrainConfig(
        chunk_size=100,
        top_k=5,
        similarity_threshold=0.5,
    )
    trainer = Trainer(config)
    result = trainer.train(sample_data, output_path=str(tmp_path / "test.artifact"))
    
    assert result.config.chunk_size == 100
    assert result.config.top_k == 5
    assert result.config.similarity_threshold == 0.5


def test_chunking(tmp_path):
    """Test text chunking with long content."""
    long_text = "A" * 1000  # 1000 characters
    data = [{"id": "1", "text": long_text}]
    
    config = TrainConfig(chunk_size=200, chunk_overlap=50)
    trainer = Trainer(config)
    result = trainer.train(data, output_path=str(tmp_path / "test.artifact"))
    
    # Should have created multiple chunks
    assert result.record_count == 1  # Still one record
