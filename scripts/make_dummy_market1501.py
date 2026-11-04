"""
Generate a TINY synthetic dataset that mimics the Market-1501 folder layout and
filename convention. Its ONLY purpose is to smoke-test the loader code when the
real dataset is not present. The images are random noise, so it produces NO
meaningful Re-ID results and must never be used for any experiment.

Layout produced (under --out):
    <out>/bounding_box_train/<pid>_c<cam>s1_<frame>_00.jpg
    <out>/query/...
    <out>/bounding_box_test/...   (includes a few pid=-1 junk and pid=0 distractors)

Run:
    python scripts/make_dummy_market1501.py
    python scripts/make_dummy_market1501.py --out data/datasets/_dummy_market1501
"""

import argparse
import os

import numpy as np
from PIL import Image


def _save_noise_image(path, h=128, w=64):
    arr = np.random.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _make_split(folder, pids, cams, imgs_per_pid_cam, add_junk=False,
                add_distractor=False, frame_start=0):
    os.makedirs(folder, exist_ok=True)
    frame = frame_start
    for pid in pids:
        for cam in cams:
            for _ in range(imgs_per_pid_cam):
                fname = f"{pid:04d}_c{cam}s1_{frame:06d}_00.jpg"
                _save_noise_image(os.path.join(folder, fname))
                frame += 1
    if add_distractor:                       # pid 0 = distractor, kept in gallery
        for cam in cams:
            fname = f"0000_c{cam}s1_{frame:06d}_00.jpg"
            _save_noise_image(os.path.join(folder, fname))
            frame += 1
    if add_junk:                             # pid -1 = junk, must be dropped
        for cam in cams:
            fname = f"-1_c{cam}s1_{frame:06d}_00.jpg"
            _save_noise_image(os.path.join(folder, fname))
            frame += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=os.path.join("data", "datasets", "_dummy_market1501"),
        help="output folder for the dummy dataset (relative to project root).",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    cams = [1, 2, 3, 4, 5, 6]
    train_pids = list(range(1, 21))          # 20 train identities
    query_pids = list(range(21, 31))         # 10 held-out identities
    gallery_pids = list(range(21, 31))       # same 10 ids appear in gallery

    print(f"[dummy] writing synthetic Market-1501 to: {args.out}")
    _make_split(os.path.join(args.out, "bounding_box_train"),
                train_pids, cams, imgs_per_pid_cam=2)
    _make_split(os.path.join(args.out, "query"),
                query_pids, cams[:3], imgs_per_pid_cam=1)
    _make_split(os.path.join(args.out, "bounding_box_test"),
                gallery_pids, cams, imgs_per_pid_cam=2,
                add_junk=True, add_distractor=True)

    print("[dummy] done. NOTE: images are random noise -- code test only, "
          "NOT for experiments.")


if __name__ == "__main__":
    main()
