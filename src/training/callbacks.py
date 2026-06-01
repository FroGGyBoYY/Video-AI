"""Training callback placeholders."""

from __future__ import annotations


class Callback:
    """Base callback placeholder."""

    def on_step_end(self, step: int) -> None:
        """Hook called at the end of a training step."""

