"""Model factory and exports for all Re-ID architecture phases."""

from .backbone import ResNet50Baseline, build_model as build_baseline
from .mgn import MultiGranularNet, build_mgn
from .reliability import ReliabilityMGN, build_reliability
from .domain import DomainGeneralizableModel, build_domain_model

__all__ = [
    "ResNet50Baseline",
    "MultiGranularNet",
    "ReliabilityMGN",
    "DomainGeneralizableModel",
    "build_model",
    "build_baseline",
    "build_mgn",
    "build_reliability",
    "build_domain_model",
]

def build_model(cfg, num_classes):
    """Instantiate the configured model architecture for `num_classes` identities."""
    name = cfg.get("model", {}).get("name", "resnet50_baseline")
    if name in ("resnet50_baseline", "baseline"):
        return build_baseline(cfg, num_classes)
    if name in ("mgn", "multigranular", "multi_granular"):
        return build_mgn(cfg, num_classes)
    if name in ("reliability", "reliability_mgn", "adaptive"):
        return build_reliability(cfg, num_classes)
    if name in ("domain", "domain_generalization", "phase6"):
        return build_domain_model(cfg, num_classes)
    raise ValueError(
        f"[models] Unknown model name '{name}'. "
        f"Use 'resnet50_baseline', 'mgn', 'reliability', or 'domain'."
    )
