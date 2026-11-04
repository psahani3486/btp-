"""
Config loading with project-root path resolution.

Config files store the dataset path as a path *relative to the project root*
(e.g. `data/datasets/Market-1501-v15.09.15`). This helper loads the YAML and
rewrites that relative path into an absolute one, so scripts work no matter
which directory you launch them from.
"""

import os
import yaml

# .../BTP-1/utils/config.py  ->  project root is two levels up.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(config_path):
    """
    Load a YAML config and resolve `dataset.root` to an absolute path.

    Args:
        config_path : path to a .yaml file (absolute, or relative to CWD).

    Returns:
        cfg : dict.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"[config] Config file not found: '{config_path}'")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve the dataset root relative to the project root if it is not already
    # an absolute path.
    root = cfg["dataset"]["root"]
    if not os.path.isabs(root):
        cfg["dataset"]["root"] = os.path.normpath(os.path.join(PROJECT_ROOT, root))

    return cfg
