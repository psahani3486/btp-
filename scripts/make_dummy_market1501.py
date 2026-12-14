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
    if add_distractor:
        for cam in cams:
            fname = f"0000_c{cam}s1_{frame:06d}_00.jpg"
            _save_noise_image(os.path.join(folder, fname))
            frame += 1
    if add_junk:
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
    train_pids = list(range(1, 21))
    query_pids = list(range(21, 31))
    gallery_pids = list(range(21, 31))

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
