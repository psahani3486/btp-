"""YAML configuration loader resolving relative dataset paths against project root."""

import os
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_config(config_path):
    """Load a YAML config file and normalize `dataset.root` relative to `PROJECT_ROOT`."""
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"[config] Config file not found: '{config_path}'")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = cfg["dataset"]["root"]
    if not os.path.isabs(root):
        cfg["dataset"]["root"] = os.path.normpath(os.path.join(PROJECT_ROOT, root))

    return cfg
