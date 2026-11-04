"""Loss functions."""

from .cross_entropy import CrossEntropyLabelSmooth, build_id_loss
from .triplet import TripletLoss, build_triplet_loss

__all__ = [
    "CrossEntropyLabelSmooth", "build_id_loss",
    "TripletLoss", "build_triplet_loss",
]
