"""MiDiVLA multi-scale latent-action tokenizer."""

from .latent_action_quantization_multiscale import LatentActionQuantizationMultiScale

__all__ = ["LatentActionQuantizationMultiScale", "LAQTrainer"]


def __getattr__(name):
    if name == "LAQTrainer":
        from .laq_trainer import LAQTrainer

        return LAQTrainer
    raise AttributeError(name)
