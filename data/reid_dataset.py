"""PyTorch Dataset wrapper for person Re-ID image samples."""

from PIL import Image
from torch.utils.data import Dataset

class ReIDImageDataset(Dataset):
    """Loads RGB person images and optionally applies occlusion supervision."""

    def __init__(self, data, transform=None, occ_supervisor=None):
        self.data = data
        self.transform = transform
        self.occ_supervisor = occ_supervisor

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _read_image(path):
        """Open an image file and convert it to RGB."""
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
            sample["target_r"] = target_r
        return sample
