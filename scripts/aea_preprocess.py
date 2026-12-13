#!/usr/bin/env python3
"""Turn one Aria Everyday Activities (AEA) sequence into inputs for v1.sml.

For each selected RGB frame:
  1. undistort the fisheye image to a pinhole image        (projectaria_tools)
  2. take the nearest MPS eye-gaze sample and project it
     into the *undistorted* image                           (projectaria_tools)
  3. center-crop so width/height are multiples of the tile size (v1 needs W, H % s_max == 0)
  4. write frame_XXXXXX.ppm (color, P6) and one row of gaze.csv (gx, gy = -1 if off-image)

usage:
  pip install projectaria-tools numpy
  python scripts/aea_preprocess.py path/to/loc1_script1_seq1_rec1 out_dir --every 30 --max-frames 50

then, for every row of gaze.csv:
  ./v1 @mpl procs 8 -- out_dir/frame_000000.ppm out_dir/frame_000000.bin GX GY
"""
import argparse
import csv
import os

import numpy as np
from projectaria_tools.core import calibration, data_provider, mps
from projectaria_tools.core.mps.utils import get_gaze_vector_reprojection, get_nearest_eye_gaze
from projectaria_tools.core.stream_id import StreamId


def find_gaze_csv(seq):
    # aria_dataset_downloader puts it flat in the sequence folder; older layouts nest it under mps/
    candidates = [os.path.join(seq, "general_eye_gaze.csv")] + [
        os.path.join(seq, sub, "eye_gaze", "general_eye_gaze.csv") for sub in ("mps", "MPS")
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no eye_gaze/general_eye_gaze.csv under {seq}")


def write_ppm(path, rgb):
    h, w, _ = rgb.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", help="AEA sequence folder (contains recording.vrs and mps/)")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--every", type=int, default=1, help="keep every k-th RGB frame")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = all)")
    ap.add_argument("--tile", type=int, default=64, help="s_max in v1.sml; output side is a multiple of it")
    ap.add_argument("--size", type=int, default=0, help="undistorted image side (default: native, 1408)")
    ap.add_argument("--focal", type=float, default=0.0, help="pinhole focal length (default: native)")
    ap.add_argument("--depth", type=float, default=1.0, help="gaze depth in meters if MPS gives none")
    ap.add_argument("--upright", action="store_true", help="rotate 90 deg clockwise (viewing only)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # --- camera: fisheye RGB calibration and a pinhole model with the same pose ---
    provider = data_provider.create_vrs_data_provider(os.path.join(args.seq, "recording.vrs"))
    rgb_id = StreamId("214-1")
    label = provider.get_label_from_stream_id(rgb_id)
    device_calib = provider.get_device_calibration()
    rgb_calib = device_calib.get_camera_calib(label)

    size = args.size or int(rgb_calib.get_image_size()[0])
    focal = args.focal or float(rgb_calib.get_focal_lengths()[0])
    pinhole = calibration.get_linear_camera_calibration(
        size, size, focal, label, rgb_calib.get_transform_device_camera()
    )

    crop = size - size % args.tile          # 1408 is already 22 * 64, so usually no crop
    off = (size - crop) // 2

    gaze = mps.read_eyegaze(find_gaze_csv(args.seq))

    rows = []
    for idx in range(0, provider.get_num_data(rgb_id), args.every):
        if args.max_frames and len(rows) >= args.max_frames:
            break
        image_data, record = provider.get_image_data_by_index(rgb_id, idx)
        t_ns = record.capture_timestamp_ns

        # 1. undistort
        img = calibration.distort_by_calibration(image_data.to_numpy_array(), pinhole, rgb_calib)

        # 2. gaze -> pixel in the pinhole image (nearest sample; gaze runs slower than RGB)
        gx = gy = -1
        g = get_nearest_eye_gaze(gaze, t_ns)
        if g is not None:
            depth = g.depth if getattr(g, "depth", 0) and g.depth > 0 else args.depth
            p = get_gaze_vector_reprojection(g, label, device_calib, pinhole, depth)
            if p is not None:
                gx, gy = int(round(p[0])) - off, int(round(p[1])) - off

        # 3. crop to a multiple of the tile size
        img = img[off:off + crop, off:off + crop]

        if args.upright:                      # (x, y) -> (H - 1 - y, x) for a clockwise turn
            img = np.rot90(img, k=-1)
            if gx >= 0:
                gx, gy = crop - 1 - gy, gx

        if not (0 <= gx < crop and 0 <= gy < crop):
            gx = gy = -1

        # 4. write
        name = f"frame_{idx:06d}.ppm"
        write_ppm(os.path.join(args.out, name), img)
        rows.append((idx, name, t_ns, gx, gy))
        print(f"  {name}  gaze=({gx}, {gy})", flush=True)

    with open(os.path.join(args.out, "gaze.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "file", "timestamp_ns", "gx", "gy"])
        w.writerows(rows)

    print(f"wrote {len(rows)} frames ({crop}x{crop}) to {args.out}")


if __name__ == "__main__":
    main()