"""Tests for model module."""

import pytest

from chatmix_trainer import ChatbotModel, TrainConfig, Trainer


@pytest.fixture
def trained_model(tmp_path):
    """Create a trained model for testing."""
    data = [
        {
            "id": "python",
            "question": "What is Python?",
            "answer": "Python is a high-level programming language.",
        },
        {
            "id": "javascript",
            "question": "What is JavaScript?",
            "answer": "JavaScript is a scripting language for web pages.",
        },
        {
            "id": "ai",
            "question": "What is artificial intelligence?",
            "answer": "AI is the simulation of human intelligence by machines.",
        },
    ]
    
    output = tmp_path / "test.artifact"
    trainer = Trainer()
    trainer.train(data, output_path=str(output))
    
    return ChatbotModel.from_file(str(output))


def test_load_model(tmp_path):
    """Test loading a model from artifact."""
    data = [{"id": "1", "text": "Test content"}]
    output = tmp_path / "test.artifact"
    
    trainer = Trainer()
    trainer.train(data, output_path=str(output))
    
    model = ChatbotModel.from_file(str(output))
    assert len(model.records) == 1
    assert model.records[0].id == "1"


def test_load_nonexistent_model():
    """Test loading nonexistent model raises error."""
    with pytest.raises(FileNotFoundError):
        ChatbotModel.from_file("nonexistent.artifact")


def test_retrieve_basic(trained_model):
    """Test basic retrieval."""
    matches = trained_model.retrieve("What programming language?")
    
    assert len(matches) > 0
    assert all(0 <= m.score <= 1 for m in matches)
    assert all(m.record.id in ["python", "javascript", "ai"] for m in matches)


def test_retrieve_top_k(trained_model):
    """Test top-k retrieval."""
    matches = trained_model.retrieve("programming", k=2)
    assert len(matches) <= 2


def test_retrieve_threshold(trained_model):
    """Test threshold filtering."""
    # High threshold should return fewer results
    matches_high = trained_model.retrieve("python", threshold=0.9)
    matches_low = trained_model.retrieve("python", threshold=0.1)
    
    assert len(matches_high) <= len(matches_low)


def test_retrieve_relevance_ordering(trained_model):
    """Test results are ordered by relevance."""
    matches = trained_model.retrieve("Python programming")
    
    # Scores should be descending
    scores = [m.score for m in matches]
    assert scores == sorted(scores, reverse=True)
    
    # Python record should rank highest
    if matches:
        assert matches[0].record.id == "python"


def test_retrieve_no_matches(trained_model):
    """Test query with no good matches."""
    matches = trained_model.retrieve("quantum physics", threshold=0.9)
    assert len(matches) == 0


def test_model_metadata(tmp_path):
    """Test artifact metadata."""
    data = [{"id": "1", "text": "Test"}]
    output = tmp_path / "test.artifact"
    
    config = TrainConfig(embedding_model="BAAI/bge-small-en-v1.5")
    trainer = Trainer(config)
    trainer.train(data, output_path=str(output))
    
    model = ChatbotModel.from_file(str(output))
    assert model.metadata["version"] == "1.0.0"
    assert model.metadata["record_count"] == 1
    assert "created_at" in model.metadata
