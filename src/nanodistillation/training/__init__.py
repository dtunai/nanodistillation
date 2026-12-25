"""Training loops: `NanoDistillationTrainer` runs the distillation step inside a `transformers.Trainer`."""

from .trainer import NanoDistillationTrainer, disable_dropout

__all__ = ["NanoDistillationTrainer", "disable_dropout"]
