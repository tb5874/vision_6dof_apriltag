"""Calibrate from images in every numbered data_calibration subfolder."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from pupil_apriltags import Detector

from calibrate import Capture, FAMILY, MIN_CAPTURES, TAG_IDS, calibrate, select_tags


DATA_ROOT = Path(__file__).resolve().parent / "data_calibration"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def numbered_folders() -> list[Path]:
    if not DATA_ROOT.is_dir():
        raise RuntimeError(f"Image folder does not exist: {DATA_ROOT}")
    folders = [path for path in DATA_ROOT.iterdir() if path.is_dir() and path.name.isdecimal()]
    return sorted(folders, key=lambda path: (int(path.name), path.name))


def main() -> int:
    folders = numbered_folders()
    if not folders:
        raise RuntimeError(f"No numbered folders found in {DATA_ROOT}")

    detector = Detector(families=FAMILY, nthreads=2, quad_decimate=1.0)
    captures: list[Capture] = []
    skipped: list[tuple[str, str]] = []
    image_size: tuple[int, int] | None = None
    total_images = 0

    for folder in folders:
        images = sorted(
            (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.relative_to(folder).as_posix(),
        )
        for path in images:
            total_images += 1
            name = path.relative_to(DATA_ROOT).as_posix()
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                skipped.append((name, "could not read image"))
                continue

            current_size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                image_size = current_size
            elif current_size != image_size:
                raise RuntimeError(
                    f"Image size differs: {name} is {current_size[0]}x{current_size[1]}, "
                    f"expected {image_size[0]}x{image_size[1]}. "
                    "Calibrate each camera resolution separately."
                )

            found = select_tags(detector, frame)
            if len(found) != len(TAG_IDS):
                missing = ", ".join(str(tag_id) for tag_id in TAG_IDS if tag_id not in found)
                skipped.append((name, f"missing tag IDs: {missing}"))
                continue

            corners = np.concatenate(
                [found[tag_id].corners.astype(np.float32) for tag_id in TAG_IDS]
            )
            captures.append(Capture(name, corners))

    if len(captures) < MIN_CAPTURES:
        raise RuntimeError(
            f"Need at least {MIN_CAPTURES} images with all {len(TAG_IDS)} tags; "
            f"found {len(captures)} of {total_images}."
        )
    assert image_size is not None

    result_path = calibrate(captures, image_size, DATA_ROOT)
    report = [
        "",
        "source_folders: " + ", ".join(folder.name for folder in folders),
        f"source_images: {total_images}",
        f"skipped_images: {len(skipped)}",
    ]
    if skipped:
        report += ["", "skipped_images (reason):"]
        report += [f"{name}: {reason}" for name, reason in skipped]
    with result_path.open("a", encoding="utf-8") as output:
        output.write("\n".join(report) + "\n")

    print(f"Numbered folders: {len(folders)}")
    print(f"Images: {total_images}; used: {len(captures)}; skipped: {len(skipped)}")
    print(f"Result: {result_path}")
    for line in result_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("fx:", "fy:", "cx:", "cy:", "reprojection_rms_px:")):
            print(line)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
