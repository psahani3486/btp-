"""
Phase 1 training entry point: ResNet50 Re-ID baseline (ID loss only).

Builds data -> model -> loss -> optimizer/scheduler, trains, evaluates with the
Market-1501 protocol, saves a checkpoint, logs everything, and writes a
retrieval-visualisation PNG.

Usage:
    # full run:
    python scripts/train_phase1.py --config configs/phase1_baseline.yaml

    # fast smoke test (2 epochs, few iters each) to verify the pipeline:
    python scripts/train_phase1.py --config configs/phase1_baseline.yaml \
        --epochs 2 --max-iters 20 --exp-name phase1_smoke
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (set_seed, load_config, PROJECT_ROOT, ExperimentLogger,
                   save_retrieval_grid, keep_awake)
from data import build_dataloaders
from models import build_model
from losses import build_id_loss, build_triplet_loss
from trainers import Phase1Trainer, build_optimizer, build_scheduler
from evaluation import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase1_baseline.yaml")
    p.add_argument("--epochs", type=int, default=None,
                   help="override train.max_epochs (for quick runs).")
    p.add_argument("--max-iters", type=int, default=None,
                   help="cap iterations per epoch (smoke test only).")
    p.add_argument("--exp-name", type=str, default=None,
                   help="override the experiment name.")
    p.add_argument("--no-pretrained", action="store_true",
                   help="disable ImageNet weights (offline / debugging).")
    p.add_argument("--resume", type=str, default=None,
                   help="path to a checkpoint to resume from (continues at "
                        "checkpoint epoch + 1 with the correct LR schedule).")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["max_epochs"] = args.epochs
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = ExperimentLogger(
        root=os.path.join(PROJECT_ROOT, "experiments"),
        exp_name=cfg["exp_name"], cfg=cfg,
    )
    awake = keep_awake()
    logger.log(f"device = {device}  amp = {cfg['train']['use_amp']}  "
               f"sleep_prevented = {awake}")

    # ---- data ----
    dm, loaders = build_dataloaders(cfg, verbose=True)
    num_classes = dm.num_train_pids
    logger.log(f"num_train_pids (classifier outputs) = {num_classes}")

    # ---- model / loss / optim ----
    model = build_model(cfg, num_classes).to(device)
    id_loss = build_id_loss(cfg, num_classes)

    # Optional triplet loss (Phase 2+): enabled when loss.triplet_weight > 0.
    triplet_weight = cfg.get("loss", {}).get("triplet_weight", 0.0)
    triplet_loss = build_triplet_loss(cfg) if triplet_weight > 0 else None

    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.log(f"model = {cfg['model']['name']} | params = {n_params:.1f}M | "
               f"last_stride={cfg['model']['last_stride']} "
               f"bnneck={cfg['model']['use_bnneck']} "
               f"label_smoothing={cfg['loss']['label_smoothing']}")

    if triplet_loss is not None:
        logger.log(f"triplet loss ON | weight={triplet_weight} "
                   f"margin={cfg['loss'].get('triplet_margin')} "
                   f"soft_margin={cfg['loss'].get('triplet_soft_margin', False)} "
                   f"| sampler={cfg.get('sampler', {}).get('type', 'random')} "
                   f"(K={cfg.get('sampler', {}).get('num_instances', '-')})")

    trainer = Phase1Trainer(
        model, id_loss, optimizer, scheduler, device,
        use_amp=cfg["train"]["use_amp"], logger=logger,
        triplet_loss=triplet_loss, triplet_weight=triplet_weight,
    )

    # ---- training loop ----
    max_epochs = cfg["train"]["max_epochs"]
    eval_period = cfg["train"]["eval_period"]
    best_rank1 = -1.0
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}.pth")
    last_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}_last.pth")

    # ---- optional resume ----
    start_epoch = 1
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        # Advance the LR scheduler to the resumed position so milestones/warmup
        # stay aligned with the original schedule.
        for _ in range(start_epoch - 1):
            scheduler.step()
        best_rank1 = ckpt.get("metrics", {}).get("rank1", -1.0)
        logger.log(f"RESUMED from '{args.resume}' at epoch {ckpt.get('epoch')} "
                   f"-> continuing at epoch {start_epoch} "
                   f"(lr {optimizer.param_groups[0]['lr']:.2e}, "
                   f"prev best Rank-1 {best_rank1*100:.2f})")

    for epoch in range(start_epoch, max_epochs + 1):
        stats = trainer.train_one_epoch(loaders["train"], epoch,
                                        max_iters=args.max_iters)
        logger.log(f"epoch {epoch:3d}/{max_epochs} | "
                   f"loss {stats['loss']:.4f} "
                   f"(id {stats['id_loss']:.4f} tri {stats['tri_loss']:.4f}) | "
                   f"acc {stats['acc']:.4f} | lr {stats['lr']:.2e}")
        logger.log_epoch(epoch, **stats)

        # Save a resumable "last" checkpoint every epoch (model + optimizer), so
        # an interruption can be recovered with --resume.
        torch.save({"model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "num_classes": num_classes,
                    "config": cfg}, last_path)

        is_last = (epoch == max_epochs)
        if is_last or (eval_period > 0 and epoch % eval_period == 0):
            res = evaluate(model, loaders["query"], loaders["gallery"], device,
                           use_amp=cfg["train"]["use_amp"])
            logger.log(f"  [eval @ epoch {epoch}] "
                       f"Rank-1 {res['rank1']*100:.2f}  "
                       f"Rank-5 {res['rank5']*100:.2f}  "
                       f"Rank-10 {res['rank10']*100:.2f}  "
                       f"mAP {res['mAP']*100:.2f}")
            if res["rank1"] > best_rank1:
                best_rank1 = res["rank1"]
                torch.save({"model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "num_classes": num_classes,
                            "config": cfg,
                            "metrics": {k: v for k, v in res.items() if k != "cmc"}},
                           ckpt_path)
                logger.log(f"  saved checkpoint (best Rank-1) -> {ckpt_path}")

    # ---- final eval + retrieval visualisation ----
    logger.log("Final evaluation + retrieval visualisation ...")
    res, cache = evaluate(model, loaders["query"], loaders["gallery"], device,
                          use_amp=cfg["train"]["use_amp"], return_cache=True)
    logger.log(f"FINAL | Rank-1 {res['rank1']*100:.2f}  "
               f"Rank-5 {res['rank5']*100:.2f}  "
               f"Rank-10 {res['rank10']*100:.2f}  mAP {res['mAP']*100:.2f}")

    vis_path = os.path.join(PROJECT_ROOT, "visualizations",
                            f"{cfg['exp_name']}_retrieval.png")
    save_retrieval_grid(cache, vis_path, num_queries=6, topk=10)
    logger.log(f"retrieval grid -> {vis_path}")

    logger.set_final(res, ckpt_path)
    logger.log("Done.")


if __name__ == "__main__":
    main()
