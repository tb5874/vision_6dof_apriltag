"""Collect AprilTag views and calibrate a monocular camera."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np
from pupil_apriltags import Detector


FAMILY = "tagStandard41h12"
TAG_IDS = tuple(range(8))
MIN_CAPTURES = 15
OUTPUT_ROOT = Path(__file__).resolve().parent / "data_output"
KEEP_CURRENT_FOCUS = object()

# pupil_apriltags returns corners in this order: bottom-left, bottom-right,
# top-right, top-left. The 4x2 SVG has 30 mm square images with 5 mm gaps.
# A detected tag side spans 5/9 of its image. Neighboring tag centers are
# (30 + 5) / (30 * 5/9) = 2.1 detected tag sides apart in both directions.
# Physical scale cancels for intrinsics; the layout ratio must stay fixed.
TAG_CORNERS = np.array(
    [
        [-0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, -0.5, 0.0],
        [-0.5, -0.5, 0.0],
    ],
    dtype=np.float32,
)
TAG_CENTER_PITCH = (30.0 + 5.0) / (30.0 * 5.0 / 9.0)
TAG_GRID_POSITIONS = tuple((tag_id % 2, tag_id // 2) for tag_id in TAG_IDS)
OBJECT_CORNERS = np.concatenate(
    [
        TAG_CORNERS
        + np.array([column * TAG_CENTER_PITCH, row * TAG_CENTER_PITCH, 0.0], dtype=np.float32)
        for column, row in TAG_GRID_POSITIONS
    ]
)


@dataclass
class Capture:
    filename: str
    corners: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, help="Requested camera width in pixels")
    parser.add_argument("--height", type=int, help="Requested camera height in pixels")
    parser.add_argument(
        "--focus",
        nargs="?",
        type=int,
        const=KEEP_CURRENT_FOCUS,
        default=None,
        metavar="VALUE",
        help="Use manual focus; omit VALUE to keep the camera's current focus position",
    )
    return parser.parse_args()


def open_camera(index: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            return camera
        camera.release()
    raise RuntimeError(f"Cannot open camera index {index}. Try --camera-index 1.")


def configure_focus(camera: cv2.VideoCapture, requested: object) -> None:
    """Enable manual focus and optionally set its numeric position."""
    if requested is None:
        return

    try:
        previous_focus = camera.get(cv2.CAP_PROP_FOCUS) if requested is KEEP_CURRENT_FOCUS else None
        accepted = camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        mode = camera.get(cv2.CAP_PROP_AUTOFOCUS)
        backend = int(camera.get(cv2.CAP_PROP_BACKEND))
    except cv2.error as exc:
        raise RuntimeError(f"Could not switch to manual focus: {exc}") from exc

    if not accepted:
        raise RuntimeError("Camera rejected manual focus mode. Check camera settings.")
    # DirectShow reports camera-control flags: 1=auto, 2=manual.
    # Media Foundation reports a Boolean: 1=auto, 0=manual.
    if backend == cv2.CAP_DSHOW and mode != 2:
        raise RuntimeError(f"Camera did not report DirectShow manual focus mode (reported {mode:g}).")
    if backend == cv2.CAP_MSMF and mode != 0:
        raise RuntimeError(f"Camera did not report Media Foundation manual focus mode (reported {mode:g}).")
    print(f"Manual focus mode: on (camera reports {mode:g}).")

    if requested is KEEP_CURRENT_FOCUS and previous_focus is not None and previous_focus >= 0:
        # Some backends change the focus position while switching modes.
        current_focus = camera.get(cv2.CAP_PROP_FOCUS)
        if current_focus != previous_focus and not camera.set(cv2.CAP_PROP_FOCUS, previous_focus):
            raise RuntimeError("Camera changed focus while entering manual mode and could not restore it.")
    elif requested is not KEEP_CURRENT_FOCUS:
        try:
            focus_set = camera.set(cv2.CAP_PROP_FOCUS, requested)
        except cv2.error as exc:
            raise RuntimeError(f"Could not set focus to {requested}: {exc}") from exc
        if not focus_set:
            raise RuntimeError(f"Camera rejected focus value {requested}.")

    actual = camera.get(cv2.CAP_PROP_FOCUS)
    if actual == -1:
        print("Focus position: camera did not report a numeric value.")
    elif requested is KEEP_CURRENT_FOCUS:
        print(f"Focus position: {actual:g} (kept current camera value).")
    else:
        print(f"Focus position: requested {requested}, camera reports {actual:g}.")


def select_tags(detector: Detector, frame: np.ndarray) -> dict[int, object]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = {}
    for detection in detector.detect(gray):
        if detection.tag_family != FAMILY.encode("ascii") or detection.tag_id not in TAG_IDS:
            continue
        previous = found.get(detection.tag_id)
        if previous is None or detection.decision_margin > previous.decision_margin:
            found[detection.tag_id] = detection
    return found


def is_new_view(corners: np.ndarray, captures: list[Capture], image_size: tuple[int, int]) -> bool:
    if not captures:
        return True
    diagonal = np.hypot(*image_size)
    return all(
        np.mean(np.linalg.norm(corners - capture.corners, axis=1)) / diagonal >= 0.035
        for capture in captures
    )


def draw_preview(
    frame: np.ndarray, detections: dict[int, object], captures: list[Capture], message: str
) -> np.ndarray:
    preview = frame.copy()
    for tag_id, detection in detections.items():
        corners = np.round(detection.corners).astype(np.int32)
        cv2.polylines(preview, [corners], True, (0, 255, 0), 2)
        for i, (x, y) in enumerate(corners):
            cv2.circle(preview, (int(x), int(y)), 5, (0, 0, 255), -1)
            cv2.putText(preview, f"{tag_id}:{i}", (int(x) + 7, int(y) - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    lines = [
        f"Tags 0-7: {len(detections)}/{len(TAG_IDS)}  Captures: {len(captures)}/{MIN_CAPTURES}",
        "SPACE: save view    C: calibrate/save TXT    Q: quit",
        message,
    ]
    for i, line in enumerate(lines):
        y = 30 + i * 30
        cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return preview


def calibrate(captures: list[Capture], image_size: tuple[int, int], output_dir: Path) -> Path:
    object_points = [OBJECT_CORNERS.copy() for _ in captures]
    image_points = [capture.corners.astype(np.float32) for capture in captures]
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=cv2.CALIB_FIX_K3,
    )
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or fx <= 0 or fy <= 0:
        raise RuntimeError("Calibration produced invalid values. Capture more varied views.")

    per_view_errors = []
    for object_corners, image_corners, rotation, translation in zip(
        object_points, image_points, rotations, translations
    ):
        projected, _ = cv2.projectPoints(
            object_corners, rotation, translation, matrix, distortion
        )
        delta = projected.reshape(-1, 2) - image_corners
        per_view_errors.append(float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))))

    result_path = output_dir / "camera_intrinsics.txt"
    lines = [
        "AprilTag camera calibration",
        f"family: {FAMILY}",
        "board: tag41_12_sum_4x2.svg (4 rows x 2 columns; IDs 0-1 / 2-3 / 4-5 / 6-7)",
        "tag_ids: " + ", ".join(str(tag_id) for tag_id in TAG_IDS),
        f"tag_center_pitch_in_tag_sides: {TAG_CENTER_PITCH:.6f}",
        f"image_width_px: {image_size[0]}",
        f"image_height_px: {image_size[1]}",
        f"captures: {len(captures)}",
        "",
        f"fx: {fx:.6f}",
        f"fy: {fy:.6f}",
        f"cx: {cx:.6f}",
        f"cy: {cy:.6f}",
        "",
        "distortion_model: OpenCV (k1, k2, p1, p2, k3)",
        "distortion_coefficients: " + ", ".join(f"{v:.9f}" for v in distortion.ravel()),
        f"reprojection_rms_px: {rms:.6f}",
        "",
        "used_images (per-image reprojection RMS in px):",
    ]
    lines += [
        f"{capture.filename}: {error:.6f}"
        for capture, error in zip(captures, per_view_errors)
    ]
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result_path


def main() -> int:
    args = parse_args()
    camera = open_camera(args.camera_index)
    if args.width:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    try:
        configure_focus(camera, args.focus)
    except RuntimeError:
        camera.release()
        raise

    detector = Detector(families=FAMILY, nthreads=2, quad_decimate=1.0)
    captures: list[Capture] = []
    session_dir: Path | None = None
    image_size: tuple[int, int] | None = None
    message = "Show all eight tags; move and tilt the board between captures."
    window_name = "AprilTag camera calibration"

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera opened but did not return a frame.")
            current_size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                image_size = current_size
                print(f"Camera image size: {image_size[0]} x {image_size[1]}")
            elif current_size != image_size:
                raise RuntimeError("Camera resolution changed during capture. Restart calibration.")

            detections = select_tags(detector, frame)
            preview = draw_preview(frame, detections, captures, message)
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if len(detections) != len(TAG_IDS):
                    missing = ", ".join(str(tag_id) for tag_id in TAG_IDS if tag_id not in detections)
                    message = f"Missing tag ID {missing}. Show all eight tags clearly."
                    continue
                corners = np.concatenate(
                    [detections[tag_id].corners.astype(np.float32) for tag_id in TAG_IDS]
                )
                if not is_new_view(corners, captures, image_size):
                    message = "View too similar. Move or tilt the tag more."
                    continue
                if session_dir is None:
                    session_dir = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
                    (session_dir / "images").mkdir(parents=True, exist_ok=True)
                    print(f"Saving to: {session_dir}")
                filename = f"images/frame_{len(captures) + 1:03d}.png"
                if not cv2.imwrite(str(session_dir / filename), frame):
                    raise RuntimeError(f"Could not save {filename}")
                captures.append(Capture(filename, corners))
                message = f"Saved {filename}. Use a different position and tilt."
                print(message)
            if key == ord("c"):
                if len(captures) < MIN_CAPTURES:
                    message = f"Need at least {MIN_CAPTURES} different views; have {len(captures)}."
                    continue
                assert session_dir is not None
                try:
                    result_path = calibrate(captures, image_size, session_dir)
                except cv2.error as exc:
                    message = "Calibration failed. Capture more varied views."
                    print(f"{message}\n{exc}")
                else:
                    message = f"Saved {result_path.name}; see console for full path."
                    print(f"Calibration result: {result_path}")
                    print(result_path.read_text(encoding="utf-8"))
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
