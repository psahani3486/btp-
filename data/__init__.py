"""
Data package for the Multi-Granular Domain-Generalizable Re-ID project.

Contains:
  - market1501.py     : parses the Market-1501 directory into split lists
  - dukemtmc.py       : parses the DukeMTMC-reID directory into split lists
  - reid_dataset.py   : torch Dataset that returns {image, person_id, camera_id, path}
  - transforms.py     : image preprocessing / augmentation
  - build.py          : assembles Datasets + DataLoaders from a config dict
"""

from .market1501 import Market1501
from .dukemtmc import DukeMTMC
from .reid_dataset import ReIDImageDataset
from .transforms import build_transforms
from .build import build_dataloaders
from .sampler import RandomIdentitySampler
from .occlusion_supervision import OcclusionSupervisor, target_reliability

__all__ = [
    "Market1501",
    "DukeMTMC",
    "ReIDImageDataset",
    "build_transforms",
    "build_dataloaders",
    "RandomIdentitySampler",
    "OcclusionSupervisor",
    "target_reliability",
]
