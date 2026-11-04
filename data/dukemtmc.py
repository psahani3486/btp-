"""
DukeMTMC-reID directory parser.

Parsed into train / query / gallery splits of (image_path, person_id, camera_id).
Used primarily for Cross-Domain Generalization evaluation (Market -> Duke).
"""

import os
import re
import glob


class DukeMTMC:
    """
    Parse DukeMTMC-reID dataset root into train / query / gallery splits.
    """
    _pattern = re.compile(r"([-\d]+)_c(\d)")

    def __init__(self, root="DukeMTMC-reID",
                 train_dir="bounding_box_train",
                 query_dir="query",
                 gallery_dir="bounding_box_test",
                 verbose=True):
        self.root = root
        self.train_path = os.path.join(root, train_dir)
        self.query_path = os.path.join(root, query_dir)
        self.gallery_path = os.path.join(root, gallery_dir)

        self.train = self._process_dir(self.train_path, relabel=True)
        self.query = self._process_dir(self.query_path, relabel=False)
        self.gallery = self._process_dir(self.gallery_path, relabel=False)

        self.num_train_pids, self.num_train_imgs, self.num_train_cams = self._stats(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = self._stats(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = self._stats(self.gallery)

        if verbose:
            print("=" * 60)
            print("DukeMTMC-reID dataset summary:")
            print(f"  root:    {self.root}")
            print(f"  train:   {self.num_train_pids:5d} IDs  | {self.num_train_imgs:6d} images | {self.num_train_cams} cameras")
            print(f"  query:   {self.num_query_pids:5d} IDs  | {self.num_query_imgs:6d} images | {self.num_query_cams} cameras")
            print(f"  gallery: {self.num_gallery_pids:5d} IDs  | {self.num_gallery_imgs:6d} images | {self.num_gallery_cams} cameras")
            print("=" * 60)

    def _process_dir(self, dir_path, relabel=False):
        if not os.path.isdir(dir_path):
            return []
        img_paths = glob.glob(os.path.join(dir_path, "*.jpg"))
        pattern = self._pattern

        pid_container = set()
        for p in img_paths:
            fname = os.path.basename(p)
            m = pattern.search(fname)
            if not m:
                continue
            pid = int(m.group(1))
            if pid == -1:
                continue
            pid_container.add(pid)

        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        data = []
        for p in img_paths:
            fname = os.path.basename(p)
            m = pattern.search(fname)
            if not m:
                continue
            pid, camid = int(m.group(1)), int(m.group(2))
            if pid == -1:
                continue
            if relabel:
                pid = pid2label[pid]
            data.append((p, pid, camid))
        return data

    @staticmethod
    def _stats(data):
        if not data:
            return 0, 0, 0
        pids = {pid for _, pid, _ in data}
        cams = {cam for _, _, cam in data}
        return len(pids), len(data), len(cams)

