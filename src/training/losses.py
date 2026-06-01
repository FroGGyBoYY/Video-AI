"""Loss placeholders."""

from __future__ import annotations


def diffusion_mse_loss_name() -> str:
    """Name the first planned training loss without importing torch."""
    return "velocity_or_noise_mse"

