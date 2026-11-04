"""
Evaluate a trained Phase-1 checkpoint (no training) and write a retrieval grid.

Usage:
    python scripts/eval_phase1.py --config configs/phase1_baseline.yaml \
        --checkpoint checkpoints/phase1_baseline.pth
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import set_seed, load_config, PROJECT_ROOT, save_retrieval_grid
from data import build_dataloaders
from models import build_model
from evaluation import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase1_baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num-queries", type=int, default=6)
    p.add_argument("--topk", type=int, default=10)
    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dm, loaders = build_dataloaders(cfg, verbose=True)
    model = build_model(cfg, dm.num_train_pids).to(device)

    # weights_only=False: our own checkpoint bundles the config dict too.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint '{args.checkpoint}' (epoch {ckpt.get('epoch','?')}).")

    res, cache = evaluate(model, loaders["query"], loaders["gallery"], device,
                          use_amp=cfg["train"]["use_amp"], return_cache=True)
    print(f"Rank-1 {res['rank1']*100:.2f}  Rank-5 {res['rank5']*100:.2f}  "
          f"Rank-10 {res['rank10']*100:.2f}  mAP {res['mAP']*100:.2f}")

    vis_path = os.path.join(PROJECT_ROOT, "visualizations",
                            f"{cfg['exp_name']}_retrieval.png")
    save_retrieval_grid(cache, vis_path, num_queries=args.num_queries, topk=args.topk)
    print(f"retrieval grid -> {vis_path}")


if __name__ == "__main__":
    main()
