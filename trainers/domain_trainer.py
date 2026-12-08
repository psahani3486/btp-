"""
End-to-end Domain-Generalizable Trainer (Unfrozen ResNet50-IBN-a + Progressive GRL).

Supports training DomainGeneralizableModel with:
  * Unfrozen (or frozen) Multi-Granular ResNet50-IBN-a backbone with differential LR
  * Adaptive Reliability MLP supervised by train-time OcclusionSupervisor
  * Progressive DANN GRL alpha schedule: 0 -> max_alpha across epochs
  * Composite loss: ID (fused + branch aux) + Batch-Hard Triplet + Sup + Domain GRL
"""

import torch
import torch.nn as nn
from tqdm import tqdm

from models.domain import compute_grl_alpha
from utils.meters import AverageMeter, accuracy


class DomainDGTrainer:
    def __init__(self, model, id_loss, triplet_loss, optimizer, scheduler,
                 device, max_epochs=30, use_amp=True, triplet_weight=1.0,
                 sup_weight=1.0, domain_weight=0.2, branch_aux_weight=0.5,
                 progressive_grl=True, max_grl_alpha=1.0, grad_clip=5.0):
        self.model = model
        self.id_loss = id_loss
        self.triplet_loss = triplet_loss
        self.domain_loss = nn.CrossEntropyLoss()
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_epochs = max_epochs
        self.use_amp = use_amp and device.type == "cuda"
        self.triplet_weight = triplet_weight
        self.sup_weight = sup_weight
        self.domain_weight = domain_weight
        self.branch_aux_weight = branch_aux_weight
        self.progressive_grl = progressive_grl
        self.max_grl_alpha = max_grl_alpha
        self.grad_clip = grad_clip
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.branch_names = list(model.branch_names)

    def train_one_epoch(self, loader, epoch, max_iters=None):
        self.model.train()
        loss_m, id_m, tri_m, sup_m, dom_m, acc_m, cam_acc_m = (
            AverageMeter() for _ in range(7)
        )
        w_m = [AverageMeter() for _ in self.branch_names]
        n_batches = min(len(loader), max_iters) if max_iters else len(loader)

        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for it, batch in enumerate(pbar):
            if self.progressive_grl:
                progress = ((epoch - 1) * n_batches + it) / max(self.max_epochs * n_batches, 1)
                alpha = compute_grl_alpha(progress, self.max_grl_alpha)
                self.model.set_grl_alpha(alpha)

            imgs = batch["image"].to(self.device, non_blocking=True)
            pids = batch["person_id"].to(self.device, non_blocking=True)
            camids = batch["camera_id"].to(self.device, non_blocking=True)
            target_r = batch.get("target_r")
            if target_r is not None:
                target_r = target_r.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=self.use_amp):
                out = self.model(imgs, targets=pids)
                fused_logits = out["fused_logits"]
                fused_feat = out["fused_feature"]
                domain_logits = out["domain_logits"]
                weights = out["weights"]
                branch_logits = out.get("branch_logits")

                l_id = self.id_loss(fused_logits, pids)

                # Auxiliary per-branch ID loss keeps branches calibrated when unfrozen
                if branch_logits is not None and self.branch_aux_weight > 0:
                    l_aux = sum(
                        self.id_loss(branch_logits[b], pids) for b in self.branch_names
                    ) / len(self.branch_names)
                    l_id = l_id + self.branch_aux_weight * l_aux

                if self.triplet_loss is not None:
                    l_tri = self.triplet_loss(fused_feat.float(), pids)
                else:
                    l_tri = torch.zeros((), device=imgs.device)

                if self.sup_weight > 0 and target_r is not None:
                    logr = torch.log(weights.float().clamp_min(1e-8))
                    l_sup = -(target_r * logr).sum(dim=1).mean()
                else:
                    l_sup = torch.zeros((), device=imgs.device)

                # Clamp camera labels within [0, num_domains - 1]
                cam_targets = camids.clamp(min=0, max=self.model.num_domains - 1)
                l_dom = self.domain_loss(domain_logits, cam_targets)

                loss = (
                    l_id
                    + self.triplet_weight * l_tri
                    + self.sup_weight * l_sup
                    + self.domain_weight * l_dom
                )

            self.scaler.scale(loss).backward()
            if self.grad_clip and self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.grad_clip,
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = imgs.size(0)
            loss_m.update(loss.item(), bs)
            id_m.update(float(l_id.item()), bs)
            tri_m.update(float(l_tri.item()), bs)
            sup_m.update(float(l_sup.item()), bs)
            dom_m.update(float(l_dom.item()), bs)
            acc_m.update(accuracy(fused_logits.detach(), pids), bs)
            cam_acc_m.update(accuracy(domain_logits.detach(), cam_targets), bs)
            wmean = weights.detach().float().mean(dim=0)
            for i in range(len(self.branch_names)):
                w_m[i].update(float(wmean[i].item()), bs)

            pbar.set_postfix(
                loss=f"{loss_m.avg:.3f}",
                id_acc=f"{acc_m.avg:.2f}",
                cam_acc=f"{cam_acc_m.avg:.2f}",
                w=f"{w_m[0].avg:.2f}/{w_m[1].avg:.2f}/{w_m[2].avg:.2f}",
            )
            if max_iters is not None and (it + 1) >= max_iters:
                break

        self.scheduler.step()
        return {
            "loss": loss_m.avg,
            "id_loss": id_m.avg,
            "tri_loss": tri_m.avg,
            "sup_loss": sup_m.avg,
            "dom_loss": dom_m.avg,
            "id_acc": acc_m.avg,
            "cam_acc": cam_acc_m.avg,
            "lr": self.optimizer.param_groups[-1]["lr"],
            "weights": {b: w_m[i].avg for i, b in enumerate(self.branch_names)},
        }
