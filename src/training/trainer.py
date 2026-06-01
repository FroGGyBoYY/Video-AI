"""Training loop placeholder."""

from __future__ import annotations

from typing import Any

from src.models.base import BaseTrainingLoop


class Trainer(BaseTrainingLoop):
    """No-op trainer boundary for future LoRA/full fine-tuning."""

    def train(self, config: dict[str, Any]) -> None:
        raise NotImplementedError("Training is intentionally out of scope for the MVP")

    def validate(self, config: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("Validation is intentionally out of scope for the MVP")

