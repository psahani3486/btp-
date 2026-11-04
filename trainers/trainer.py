"""
Phase-1 trainer: identity-classification training loop.

One epoch:
    for each batch:
        logits, _ = model(images)        # forward
        loss = id_loss(logits, pids)     # cross-entropy
        backward + optimizer step        # (with AMP if enabled)
    step the LR scheduler (once per epoch)

Mixed precision (AMP) is used by default because the GPU here has only 4 GB of
VRAM; AMP roughly halves activation memory and speeds things up, letting us fit
a batch size of 32 with ResNet50.
"""

import torch
from tqdm import tqdm

from utils.meters import AverageMeter, accuracy


class Phase1Trainer:
    """
    General Re-ID trainer (used from Phase 1 onward).

    Loss = L_ID  [+ triplet_weight * L_triplet]

      * L_ID      : cross-entropy on the classifier logits.
      * L_triplet : optional batch-hard triplet loss on the GLOBAL feature
                    (the pre-classifier embedding the model returns in train
                    mode). Enabled by passing `triplet_loss`; if None the trainer
                    behaves exactly like the Phase-1 ID-only baseline.
    """

    def __init__(self, model, id_loss, optimizer, scheduler, device,
                 use_amp=True, logger=None, triplet_loss=None, triplet_weight=1.0):
        self.model = model
        self.id_loss = id_loss
        self.triplet_loss = triplet_loss
        self.triplet_weight = triplet_weight
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"
        self.logger = logger
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train_one_epoch(self, loader, epoch, max_iters=None):
        self.model.train()
        loss_meter = AverageMeter()
        id_meter = AverageMeter()
        tri_meter = AverageMeter()
        acc_meter = AverageMeter()

        lr = self.optimizer.param_groups[0]["lr"]
        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for it, batch in enumerate(pbar):
            imgs = batch["image"].to(self.device, non_blocking=True)
            pids = batch["person_id"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=self.use_amp):
                logits, global_feat = self.model(imgs)
                l_id = self.id_loss(logits, pids)
                if self.triplet_loss is not None:
                    # Triplet operates in float32 for numerical stability of the
                    # pairwise distances (sqrt); global_feat may be half under AMP.
                    l_tri = self.triplet_loss(global_feat.float(), pids)
                    loss = l_id + self.triplet_weight * l_tri
                else:
                    l_tri = torch.zeros((), device=imgs.device)
                    loss = l_id

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = imgs.size(0)
            loss_meter.update(loss.item(), bs)
            id_meter.update(l_id.item(), bs)
            tri_meter.update(float(l_tri.item()), bs)
            acc_meter.update(accuracy(logits.detach(), pids), bs)
            pbar.set_postfix(loss=f"{loss_meter.avg:.3f}",
                             acc=f"{acc_meter.avg:.3f}")

            if max_iters is not None and (it + 1) >= max_iters:
                break

        self.scheduler.step()
        return {"loss": loss_meter.avg, "id_loss": id_meter.avg,
                "tri_loss": tri_meter.avg, "acc": acc_meter.avg, "lr": lr}
