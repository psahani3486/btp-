"""
Market-1501 directory parser.

This module does NOT load images. It only walks the dataset folders and turns
them into three plain Python lists of (image_path, person_id, camera_id)
tuples: one each for `train`, `query`, and `gallery`. The torch Dataset
(reid_dataset.py) consumes these lists.

--------------------------------------------------------------------------
Market-1501 filename convention
--------------------------------------------------------------------------
Example file: 0002_c1s1_000451_03.jpg
    0002    -> person identity (0000 .. 1501)
    c1      -> camera 1        (cameras are numbered 1..6)
    s1      -> sequence 1      (we do not use the sequence field)
    000451  -> video frame number
    03      -> detection index within that frame

Special identity values you must handle:
    -1  -> "junk": false detections (bad bounding boxes). Appear in the gallery
           only. They are never a correct match and are ignored during the
           standard evaluation, so we drop them at load time (same as the
           widely-used torchreid convention).
     0  -> "distractor": background / other people used to make retrieval
           harder. These are KEPT in the gallery on purpose.
--------------------------------------------------------------------------
"""

import os
import re
import glob


class Market1501:
    """
    Parse a Market-1501 dataset root into train / query / gallery splits.

    Args:
        root        : path to the extracted 'Market-1501-v15.09.15' folder.
        train_dir   : sub-folder holding training images.
        query_dir   : sub-folder holding query images.
        gallery_dir : sub-folder holding gallery (test) images.
        verbose     : if True, print a summary table after parsing.

    After construction the useful attributes are:
        .train / .query / .gallery : list[(path, pid, camid)]
        .num_train_pids / .num_query_pids / .num_gallery_pids : int
        .num_train_imgs / .num_query_imgs / .num_gallery_imgs : int
        .num_train_cams (etc.)                                : int

    Important detail:
        Training person IDs are RELABELED to a contiguous range
        0 .. num_train_pids-1. A classifier needs class indices with no gaps.
        Query and gallery keep their ORIGINAL person IDs, because evaluation
        matches a query PID against gallery PIDs by their true identity.
    """

    # Matches the leading "<pid>_c<cam>" part of the filename.
    # pid may be negative (junk = -1), hence the [-\d]+ character class.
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

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def _check_before_run(self):
        """Fail loudly with a clear message if a required folder is missing."""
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

    # ------------------------------------------------------------------ #
    # Core parsing
    # ------------------------------------------------------------------ #
    def _parse_name(self, img_path):
        """Return (pid, camid) parsed from a filename. camid is 0-indexed."""
        fname = os.path.basename(img_path)
        match = self._pattern.search(fname)
        if match is None:
            raise ValueError(
                f"[Market1501] Filename '{fname}' does not match the expected "
                f"'<pid>_c<cam>...' pattern. Is this really a Market-1501 image?"
            )
        pid_str, cam_str = match.groups()
        pid = int(pid_str)
        camid = int(cam_str) - 1        # cameras 1..6 -> 0..5 (0-indexed)
        return pid, camid

    def _process_dir(self, dir_path, relabel=False):
        """
        Turn one folder of .jpg files into a list of (path, pid, camid).

        Returns:
            data      : list[(path, pid, camid)]  (junk pid == -1 removed)
            num_pids  : number of distinct real identities
            num_imgs  : number of kept images
            num_cams  : number of distinct cameras seen
            num_junk  : number of skipped junk (pid == -1) images
        """
        img_paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")))
        if len(img_paths) == 0:
            raise FileNotFoundError(
                f"[Market1501] No .jpg images found in '{dir_path}'. "
                f"The folder exists but looks empty."
            )

        # First pass: collect the set of real PIDs so we can build a relabel map.
        pid_container = set()
        for p in img_paths:
            pid, _ = self._parse_name(p)
            if pid == -1:
                continue
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        # Second pass: build the actual list.
        data = []
        cam_container = set()
        num_junk = 0
        for p in img_paths:
            pid, camid = self._parse_name(p)
            if pid == -1:
                num_junk += 1
                continue                 # drop junk detections
            cam_container.add(camid)
            out_pid = pid2label[pid] if relabel else pid
            data.append((p, out_pid, camid))

        return data, len(pid_container), len(data), len(cam_container), num_junk

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def print_summary(self):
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
