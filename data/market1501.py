"""Market-1501 dataset parser producing `(path, person_id, camera_id)` splits."""

import os
import re
import glob

class Market1501:
    """Parses Market-1501 train, query, and gallery directories (0-indexed cameras)."""

    _pattern = re.compile(r"([-\d]+)_c(\d)")

    def __init__(self, root, train_dir="bounding_box_train",
                 query_dir="query", gallery_dir="bounding_box_test",
                 verbose=True):
        self.root = root
        self.train_dir = os.path.join(root, train_dir)
        self.query_dir = os.path.join(root, query_dir)
        self.gallery_dir = os.path.join(root, gallery_dir)

        self._check_before_run()

        self.train, self.num_train_pids, self.num_train_imgs, \
            self.num_train_cams, self._train_junk = \
            self._process_dir(self.train_dir, relabel=True)

        self.query, self.num_query_pids, self.num_query_imgs, \
            self.num_query_cams, self._query_junk = \
            self._process_dir(self.query_dir, relabel=False)

        self.gallery, self.num_gallery_pids, self.num_gallery_imgs, \
            self.num_gallery_cams, self._gallery_junk = \
            self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            self.print_summary()

    def _check_before_run(self):
        """Verify that dataset root and all three split directories exist."""
        required = {
            "dataset root": self.root,
            "train dir": self.train_dir,
            "query dir": self.query_dir,
            "gallery dir": self.gallery_dir,
        }
        for label, path in required.items():
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"[Market1501] Missing {label}: '{path}'.\n"
                    f"  -> Check `dataset.root` in your config and confirm the "
                    f"Market-1501 archive is extracted with its standard "
                    f"sub-folders (bounding_box_train / query / bounding_box_test)."
                )

    def _parse_name(self, img_path):
        """Extract `(pid, camid)` from Market-1501 filename (`camid` is 0-indexed)."""
        fname = os.path.basename(img_path)
        match = self._pattern.search(fname)
        if match is None:
            raise ValueError(
                f"[Market1501] Filename '{fname}' does not match the expected "
                f"'<pid>_c<cam>...' pattern. Is this really a Market-1501 image?"
            )
        pid_str, cam_str = match.groups()
        pid = int(pid_str)
        camid = int(cam_str) - 1
        return pid, camid

    def _process_dir(self, dir_path, relabel=False):
        """Scan `.jpg` files in `dir_path`, skipping junk (`pid == -1`)."""
        img_paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")))
        if len(img_paths) == 0:
            raise FileNotFoundError(
                f"[Market1501] No .jpg images found in '{dir_path}'. "
                f"The folder exists but looks empty."
            )

        pid_container = set()
        for p in img_paths:
            pid, _ = self._parse_name(p)
            if pid == -1:
                continue
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        data = []
        cam_container = set()
        num_junk = 0
        for p in img_paths:
            pid, camid = self._parse_name(p)
            if pid == -1:
                num_junk += 1
                continue
            cam_container.add(camid)
            out_pid = pid2label[pid] if relabel else pid
            data.append((p, out_pid, camid))

        return data, len(pid_container), len(data), len(cam_container), num_junk

    def print_summary(self):
        """Print split counts (# IDs, # images, # cameras) to stdout."""
        print("=> Market-1501 loaded")
        print("  ----------------------------------------------")
        print("  subset   | # ids | # images | # cameras")
        print("  ----------------------------------------------")
        print(f"  train    | {self.num_train_pids:5d} | {self.num_train_imgs:8d} | {self.num_train_cams:3d}")
        print(f"  query    | {self.num_query_pids:5d} | {self.num_query_imgs:8d} | {self.num_query_cams:3d}")
        print(f"  gallery  | {self.num_gallery_pids:5d} | {self.num_gallery_imgs:8d} | {self.num_gallery_cams:3d}")
        print("  ----------------------------------------------")
        print(f"  junk (pid=-1) images skipped -> "
              f"train:{self._train_junk}  query:{self._query_junk}  gallery:{self._gallery_junk}")
        print("  ----------------------------------------------")
