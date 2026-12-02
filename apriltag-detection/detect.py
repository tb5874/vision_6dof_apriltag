"""Show the 4x2 AprilTag board pose relative to a calibrated camera."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
from pupil_apriltags import Detector


HERE = Path(__file__).resolve().parent
CALIBRATION_DIR = HERE.parent / "apriltag-calibration" / "data_calibration"
INTRINSICS_PATH = CALIBRATION_DIR / "camera_intrinsics.txt"
TAG_SIZE_PATH = CALIBRATION_DIR / "tag_size.txt"
TAG_IDS = tuple(range(8))
DETECTED_SIDE_FRACTION = 5.0 / 9.0

# pupil_apriltags corner order: bottom-left, bottom-right, top-right, top-left.
# Board coordinates: X right, Y down, Z into the board; origin at board center.
TAG_CORNERS = np.array(
    [[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]],
    dtype=np.float32,
)


@dataclass(frozen=True)
class CameraCalibration:
    family: str
    image_size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray
    center_pitch_in_sides: float


def read_calibration(path: Path) -> CameraCalibration:
    if not path.is_file():
        raise RuntimeError(f"Calibration file not found: {path}")
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            values[key] = value
    try:
        if values["distortion_model"] != "OpenCV (k1, k2, p1, p2, k3)":
            raise ValueError("unsupported distortion model")
        if tuple(int(x.strip()) for x in values["tag_ids"].split(",")) != TAG_IDS:
            raise ValueError("expected tag IDs 0-7")
        if "tag41_12_sum_4x2.svg" not in values["board"]:
            raise ValueError("expected the 4x2 board")
        width = int(values["image_width_px"])
        height = int(values["image_height_px"])
        fx, fy, cx, cy = (float(values[key]) for key in ("fx", "fy", "cx", "cy"))
        distortion = np.array(
            [float(x.strip()) for x in values["distortion_coefficients"].split(",")],
            dtype=np.float64,
        )
        pitch = float(values["tag_center_pitch_in_tag_sides"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Invalid calibration file: {exc}") from exc
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if (
        width <= 0 or height <= 0 or fx <= 0 or fy <= 0 or pitch <= 0
        or distortion.shape != (5,) or not np.isfinite(matrix).all()
        or not np.isfinite(distortion).all()
    ):
        raise RuntimeError("Calibration file contains invalid camera values")
    return CameraCalibration(values["family"], (width, height), matrix, distortion, pitch)


def read_tag_size(path: Path) -> float:
    if not path.is_file():
        raise RuntimeError(f"Tag size file not found: {path}")
    try:
        size_mm = float(path.read_text(encoding="utf-8").strip())
    except ValueError as exc:
        raise RuntimeError(f"tag_size.txt must contain one number in mm: {path}") from exc
    if not np.isfinite(size_mm) or size_mm <= 0:
        raise RuntimeError("Tag size must be a positive number in mm")
    return size_mm


def board_points(tag_id: int, detected_side_mm: float, pitch_in_sides: float) -> np.ndarray:
    center = np.array(
        [(tag_id % 2 - 0.5) * pitch_in_sides, (tag_id // 2 - 1.5) * pitch_in_sides, 0],
        dtype=np.float32,
    )
    return (TAG_CORNERS + center) * detected_side_mm


def estimate_board_pose(
    detections: dict[int, object], calibration: CameraCalibration, detected_side_mm: float
) -> tuple[np.ndarray, np.ndarray, float] | None:
    if not detections:
        return None
    object_points = np.concatenate(
        [board_points(tag_id, detected_side_mm, calibration.center_pitch_in_sides)
         for tag_id in sorted(detections)]
    )
    image_points = np.concatenate(
        [detections[tag_id].corners.astype(np.float32) for tag_id in sorted(detections)]
    )
    try:
        _, rotations, translations, errors = cv2.solvePnPGeneric(
            object_points, image_points, calibration.matrix, calibration.distortion,
            flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error:
        return None
    candidates = [
        (float(error), rotation, translation)
        for rotation, translation, error in zip(rotations, translations, errors.ravel())
        if np.isfinite(rotation).all() and np.isfinite(translation).all() and translation[2, 0] > 0
    ]
    if not candidates:
        return None
    error, rotation, translation = min(candidates, key=lambda item: item[0])
    return rotation, translation, error


def open_camera(index: int) -> cv2.VideoCapture:
    backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            return camera
        camera.release()
    raise RuntimeError(f"Cannot open camera index {index}")


def add_info_panel(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Put each status item on its own line below the camera image."""
    panel = np.full((270, frame.shape[1], 3), 28, dtype=np.uint8)
    for line_number, line in enumerate(lines):
        cv2.putText(panel, line, (12, 25 + line_number * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((frame, panel))


def tag_info_lines(
    detections: dict[int, object],
    pose: tuple[np.ndarray, np.ndarray, float] | None,
    detected_side_mm: float,
    pitch_in_sides: float,
) -> list[str]:
    if pose is None:
        return [f"Detected tags: {len(detections)}/8", "No board pose available"]
    rotation, translation, error = pose
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    rx, ry, rz = rotation.ravel()
    lines = [
        f"Detected tags: {len(detections)}/8   Reprojection error: {error:.2f} px",
        "Each row: camera XYZ in mm, shared board rotation vector in rad",
    ]
    for tag_id in sorted(detections):
        center = board_points(tag_id, detected_side_mm, pitch_in_sides).mean(axis=0)
        x, y, z = (rotation_matrix @ center + translation.ravel())
        lines.append(
            f"ID {tag_id}  X:{x:.1f} Y:{y:.1f} Z:{z:.1f}  R:{rx:.2f},{ry:.2f},{rz:.2f}"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--focus", type=int, help="Set manual camera focus, e.g. --focus 280")
    args = parser.parse_args()

    calibration = read_calibration(INTRINSICS_PATH)
    outer_side_mm = read_tag_size(TAG_SIZE_PATH)
    detected_side_mm = outer_side_mm * DETECTED_SIDE_FRACTION
    detector = Detector(families=calibration.family, nthreads=2, quad_decimate=1.0)
    camera = open_camera(args.camera_index)
    try:
        width, height = calibration.image_size
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if args.focus is not None:
            if not camera.set(cv2.CAP_PROP_AUTOFOCUS, 0):
                raise RuntimeError("Camera rejected manual focus mode")
            autofocus_mode = camera.get(cv2.CAP_PROP_AUTOFOCUS)
            backend = int(camera.get(cv2.CAP_PROP_BACKEND))
            if backend == cv2.CAP_DSHOW and autofocus_mode != 2:
                raise RuntimeError(
                    f"Camera did not enter DirectShow manual focus mode (reported {autofocus_mode:g})"
                )
            if backend == cv2.CAP_MSMF and autofocus_mode != 0:
                raise RuntimeError(
                    f"Camera did not enter Media Foundation manual focus mode (reported {autofocus_mode:g})"
                )
            if not camera.set(cv2.CAP_PROP_FOCUS, args.focus):
                raise RuntimeError(f"Camera rejected focus value {args.focus}")
            print(
                f"Manual focus mode: {autofocus_mode:g}; requested: {args.focus}; "
                f"reported: {camera.get(cv2.CAP_PROP_FOCUS):g}"
            )
        print(f"Calibration: {INTRINSICS_PATH}")
        print(f"Outer tag side: {outer_side_mm:g} mm; detected side: {detected_side_mm:g} mm")
        print("Camera coordinates: X right, Y down, Z forward (mm). Press Q or Esc to quit.")

        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera opened but did not return a frame")
            if (frame.shape[1], frame.shape[0]) != calibration.image_size:
                raise RuntimeError(
                    f"Camera returned {frame.shape[1]}x{frame.shape[0]}; "
                    f"calibration requires {width}x{height}"
                )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = {
                detection.tag_id: detection
                for detection in detector.detect(gray)
                if detection.tag_family == calibration.family.encode("ascii")
                and detection.tag_id in TAG_IDS
            }
            for tag_id, detection in sorted(detections.items()):
                corners = np.round(detection.corners).astype(np.int32)
                cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
                center = tuple(np.round(detection.center).astype(int))
                cv2.putText(frame, str(tag_id), center, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)

            pose = estimate_board_pose(detections, calibration, detected_side_mm)
            if pose is not None:
                rotation, translation, error = pose
                cv2.drawFrameAxes(frame, calibration.matrix, calibration.distortion,
                                  rotation, translation, detected_side_mm, 2)
            lines = tag_info_lines(
                detections, pose, detected_side_mm, calibration.center_pitch_in_sides
            )
            cv2.imshow("AprilTag camera pose", add_info_panel(frame, lines))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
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
