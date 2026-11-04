"""
Phase 4 training: multi-granular network (global + local + fine).

Same robust infrastructure as scripts/train_phase1.py (AMP, warmup+step LR,
sleep-prevention, --resume, per-epoch recovery checkpoints), but uses the
MGN model + MGNTrainer and evaluates all three fusion configs (A/B/C).
Checkpoint selection uses config C (global+local+fine) Rank-1.

Usage:
    python scripts/train_mgn.py --config configs/phase4_mgn.yaml
    # smoke: python scripts/train_mgn.py --config configs/phase4_mgn.yaml --epochs 1 --max-iters 15 --exp-name phase4_smoke
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (set_seed, load_config, PROJECT_ROOT, ExperimentLogger,
                   keep_awake)
from data import build_dataloaders
from models import build_model
from losses import build_id_loss, build_triplet_loss
from trainers import MGNTrainer, build_optimizer, build_scheduler
from evaluation import evaluate_mgn, FUSION_CONFIGS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase4_mgn.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-iters", type=int, default=None)
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["max_epochs"] = args.epochs
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = ExperimentLogger(os.path.join(PROJECT_ROOT, "experiments"),
                              cfg["exp_name"], cfg)
    awake = keep_awake()
    logger.log(f"device={device} amp={cfg['train']['use_amp']} sleep_prevented={awake}")

    dm, loaders = build_dataloaders(cfg, verbose=True)
    num_classes = dm.num_train_pids
    logger.log(f"num_train_pids = {num_classes}")

    model = build_model(cfg, num_classes).to(device)
    id_loss = build_id_loss(cfg, num_classes)
    tw = cfg.get("loss", {}).get("triplet_weight", 0.0)
    triplet_loss = build_triplet_loss(cfg) if tw > 0 else None
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.log(f"model=mgn params={n_params:.1f}M embed_dim={cfg['model']['embed_dim']} "
               f"stripes={cfg['model']['num_stripes']} fine_grid={cfg['model']['fine_grid']} "
               f"triplet_weight={tw}")

    trainer = MGNTrainer(model, id_loss, triplet_loss, optimizer, scheduler,
                         device, use_amp=cfg["train"]["use_amp"],
                         triplet_weight=tw, logger=logger)

    max_epochs = cfg["train"]["max_epochs"]
    eval_period = cfg["train"]["eval_period"]
    best_rank1 = -1.0
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}.pth")
    last_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}_last.pth")

    start_epoch = 1
    if args.resume is not None:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        for _ in range(start_epoch - 1):
            scheduler.step()
        best_rank1 = ck.get("best_rank1", -1.0)
        logger.log(f"RESUMED from {args.resume} at epoch {ck.get('epoch')} "
                   f"-> continue at {start_epoch} (lr {optimizer.param_groups[0]['lr']:.2e})")

    # Periodic evals score only config C (fast checkpoint selection); the final
    # eval scores the full A/B/C ablation.
    C_ONLY = {"C_global_local_fine": FUSION_CONFIGS["C_global_local_fine"]}

    def run_eval(epoch, configs):
        res = evaluate_mgn(model, loaders["query"], loaders["gallery"], device,
                           use_amp=cfg["train"]["use_amp"], configs=configs)
        for name, r in res.items():
            logger.log(f"    [{name}] Rank-1 {r['rank1']*100:.2f}  mAP {r['mAP']*100:.2f}")
        return res

    for epoch in range(start_epoch, max_epochs + 1):
        stats = trainer.train_one_epoch(loaders["train"], epoch, max_iters=args.max_iters)
        logger.log(f"epoch {epoch:3d}/{max_epochs} | loss {stats['loss']:.4f} "
                   f"(id {stats['id_loss']:.4f} tri {stats['tri_loss']:.4f}) | "
                   f"acc {stats['acc']:.4f} | lr {stats['lr']:.2e}")
        logger.log_epoch(epoch, **stats)

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "num_classes": num_classes, "config": cfg,
                    "best_rank1": best_rank1}, last_path)

        if epoch == max_epochs or (eval_period > 0 and epoch % eval_period == 0):
            res = run_eval(epoch, C_ONLY)
            c_rank1 = res["C_global_local_fine"]["rank1"]
            if c_rank1 > best_rank1:
                best_rank1 = c_rank1
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "num_classes": num_classes, "config": cfg,
                            "metrics": res, "best_rank1": best_rank1}, ckpt_path)
                logger.log(f"  saved best checkpoint (config C Rank-1 {c_rank1*100:.2f}) -> {ckpt_path}")

    logger.log("Final evaluation (A/B/C fusion configs):")
    res = run_eval(max_epochs, FUSION_CONFIGS)
    logger.set_final({"config_" + k: v["rank1"] for k, v in res.items()}, ckpt_path)
    logger.log("Done.")


if __name__ == "__main__":
    main()
