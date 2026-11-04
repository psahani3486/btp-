"""
Print dataset statistics for a Re-ID dataset (no DataLoader / no images loaded).

Usage:
    python scripts/dataset_stats.py --config configs/market1501.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_config
from data import Market1501


def _split_stats(name, data):
    pids = {p for _, p, _ in data}
    cams = {c for _, _, c in data}
    per_id = {}
    for _, p, _ in data:
        per_id[p] = per_id.get(p, 0) + 1
    counts = list(per_id.values())
    avg = sum(counts) / len(counts) if counts else 0
    print(f"  {name:8s}: {len(data):6d} images | {len(pids):4d} ids | "
          f"{len(cams)} cams | imgs/id min={min(counts)} max={max(counts)} avg={avg:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/market1501.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    dm = Market1501(
        root=ds_cfg["root"],
        train_dir=ds_cfg["train_dir"],
        query_dir=ds_cfg["query_dir"],
        gallery_dir=ds_cfg["gallery_dir"],
        verbose=False,
    )

    print("Dataset statistics")
    print("-" * 60)
    _split_stats("train", dm.train)
    _split_stats("query", dm.query)
    _split_stats("gallery", dm.gallery)
    print("-" * 60)
    print(f"  junk (pid=-1) skipped -> train:{dm._train_junk} "
          f"query:{dm._query_junk} gallery:{dm._gallery_junk}")


if __name__ == "__main__":
    main()
