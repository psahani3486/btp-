"""
Torch Dataset wrapper for Re-ID image splits.

Given a list of (image_path, person_id, camera_id) tuples (produced by
Market1501), this reads each image on demand and returns a dictionary:

    {
        "image":     FloatTensor [3, H, W]  (after transform),
        "person_id": int,
        "camera_id": int,
        "path":      str,
    }

Keeping the dict shape explicit now means every later phase (baseline,
triplet, occlusion, domain generalisation) consumes the same interface.
"""

from PIL import Image
from torch.utils.data import Dataset


class ReIDImageDataset(Dataset):
    def __init__(self, data, transform=None, occ_supervisor=None):
        """
        Args:
            data      : list[(img_path, pid, camid)].
            transform : a torchvision transform applied to the PIL image.
                        If None, the raw PIL image is returned (used by the
                        visualisation utility to show un-normalised pixels).
            occ_supervisor : optional data.occlusion_supervision.OcclusionSupervisor
                        (Phase-5 attempt 3). If set, it is applied to the
                        transformed tensor and adds a "target_r" [3] field to the
                        sample (survival-based target reliability). The base
                        transform must NOT itself apply occlusion, or occlusion
                        would be double-counted.
        """
        self.data = data
        self.transform = transform
        self.occ_supervisor = occ_supervisor

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _read_image(path):
        """
        Load an image as RGB. We intentionally do NOT wrap this in a
        try/except: if a file is corrupt we want the error to surface loudly
        (project rule: do not hide errors).
        """
        return Image.open(path).convert("RGB")

    def __getitem__(self, index):
        path, pid, camid = self.data[index]
        img = self._read_image(path)
        if self.transform is not None:
            img = self.transform(img)
        sample = {
            "image": img,
            "person_id": pid,
            "camera_id": camid,
            "path": path,
        }
        if self.occ_supervisor is not None:
            img, target_r = self.occ_supervisor(img)
            sample["image"] = img
            sample["target_r"] = target_r        # [3] float, sums to 1
        return sample
