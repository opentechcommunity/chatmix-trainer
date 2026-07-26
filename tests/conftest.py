"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def reset_embedding_cache():
    """Reset any cached embedding models between tests."""
    yield
    # Cleanup would go here if needed
