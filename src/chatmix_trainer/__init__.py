"""ChatMix Trainer - Train retrieval-based chatbots from structured data."""

from chatmix_trainer.config import TrainConfig
from chatmix_trainer.model import ChatbotModel
from chatmix_trainer.trainer import TrainResult, Trainer

__version__ = "0.1.0"
__all__ = ["Trainer", "TrainConfig", "TrainResult", "ChatbotModel"]
