"""Locate the camera in a world frame fixed to one AprilTag corner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
from pupil_apriltags import Detector


CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "apriltag-calibration" / "data_calibration"
INTRINSICS_PATH = CALIBRATION_DIR / "camera_intrinsics.txt"
TAG_SIZE_PATH = CALIBRATION_DIR / "tag_size.txt"
OUTPUT_PATH = Path(__file__).resolve().parent / "camera_world.txt"
DETECTED_SIDE_FRACTION = 5.0 / 9.0

# pupil_apriltags order: corner 0 bottom-left, 1 bottom-right,
# 2 top-right, 3 top-left, in the tag's own orientation.
# World origin = corner 0; +X points 0->1, +Y points 0->3,
# +Z = X cross Y (out of the tag, toward a front-facing camera).
UNIT_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32
)


@dataclass(frozen=True)
class Calibration:
    family: str
    image_size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray


def read_inputs() -> tuple[Calibration, float]:
    if not INTRINSICS_PATH.is_file() or not TAG_SIZE_PATH.is_file():
        raise RuntimeError(f"Missing calibration input in {CALIBRATION_DIR}")
    values = {}
    for line in INTRINSICS_PATH.read_text(encoding="utf-8").splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            values[key] = value
    try:
        if values["distortion_model"] != "OpenCV (k1, k2, p1, p2, k3)":
            raise ValueError("unsupported distortion model")
        width, height = int(values["image_width_px"]), int(values["image_height_px"])
        fx, fy, cx, cy = (float(values[key]) for key in ("fx", "fy", "cx", "cy"))
        distortion = np.array(
            [float(value.strip()) for value in values["distortion_coefficients"].split(",")],
            dtype=np.float64,
        )
        outer_side_mm = float(TAG_SIZE_PATH.read_text(encoding="utf-8").strip())
        family = values["family"]
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Invalid calibration input: {exc}") from exc
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if (
        width <= 0 or height <= 0 or fx <= 0 or fy <= 0
        or distortion.shape != (5,) or not np.isfinite(matrix).all()
        or not np.isfinite(distortion).all() or not np.isfinite(outer_side_mm)
        or outer_side_mm <= 0
    ):
        raise RuntimeError("Calibration input contains invalid numbers")
    return Calibration(family, (width, height), matrix, distortion), outer_side_mm


def estimate_camera_world_pose(
    image_corners: np.ndarray, calibration: Calibration, detected_side_mm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Return camera XYZ, camera-to-world rotation, tag-to-camera rvec, pixel error."""
    object_corners = UNIT_CORNERS * detected_side_mm
    try:
        _, rotations, translations, errors = cv2.solvePnPGeneric(
            object_corners,
            image_corners.astype(np.float32),
            calibration.matrix,
            calibration.distortion,
            flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error:
        return None
    candidates = [
        (float(error), rvec, tvec)
        for rvec, tvec, error in zip(rotations, translations, errors.ravel())
        if np.isfinite(rvec).all() and np.isfinite(tvec).all() and tvec[2, 0] > 0
    ]
    if not candidates:
        return None
    error, rvec, tvec = min(candidates, key=lambda item: item[0])
    world_to_camera, _ = cv2.Rodrigues(rvec)
    camera_to_world = world_to_camera.T
    camera_xyz = -camera_to_world @ tvec
    return camera_xyz.ravel(), camera_to_world, rvec, error


def rotation_to_rpy_degrees(rotation: np.ndarray) -> tuple[float, float, float]:
    """ZYX Euler angles: roll around X, pitch around Y, yaw around Z."""
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    pitch = np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return tuple(float(np.degrees(angle)) for angle in (roll, pitch, yaw))


def open_camera(index: int) -> cv2.VideoCapture:
    backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            return camera
        camera.release()
    raise RuntimeError(f"Cannot open camera index {index}")


def draw_status(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    panel = np.full((225, frame.shape[1], 3), 28, dtype=np.uint8)
    for number, line in enumerate(lines):
        cv2.putText(panel, line, (12, 27 + 26 * number), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((frame, panel))


def save_camera_world(
    tag_id: int,
    camera_xyz: np.ndarray,
    camera_rotation: np.ndarray,
    error_px: float,
    calibration: Calibration,
    outer_side_mm: float,
) -> None:
    roll, pitch, yaw = rotation_to_rpy_degrees(camera_rotation)
    lines = [
        "Camera pose in AprilTag world coordinates",
        "world_origin: detected tag corner 0",
        "world_axes: X=corner 0 to 1, Y=corner 0 to 3, Z=X cross Y",
        "camera_frame: OpenCV optical frame (X right, Y down, Z forward)",
        f"reference_tag_id: {tag_id}",
        f"source_intrinsics: {INTRINSICS_PATH}",
        f"tag_image_side_mm: {outer_side_mm:.6f}",
        f"detected_square_side_mm: {outer_side_mm * DETECTED_SIDE_FRACTION:.6f}",
        f"image_width_px: {calibration.image_size[0]}",
        f"image_height_px: {calibration.image_size[1]}",
        "",
        f"camera_x_mm: {camera_xyz[0]:.6f}",
        f"camera_y_mm: {camera_xyz[1]:.6f}",
        f"camera_z_mm: {camera_xyz[2]:.6f}",
        f"camera_roll_deg: {roll:.6f}",
        f"camera_pitch_deg: {pitch:.6f}",
        f"camera_yaw_deg: {yaw:.6f}",
        "rotation_convention: R_world_camera = Rz(yaw) * Ry(pitch) * Rx(roll)",
        "rotation_matrix_world_camera:",
    ]
    lines.extend("  " + " ".join(f"{value:.9f}" for value in row) for row in camera_rotation)
    lines.append(f"reprojection_error_px: {error_px:.6f}")
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--focus", type=int, help="Set manual focus, e.g. --focus 280")
    args = parser.parse_args()

    calibration, outer_side_mm = read_inputs()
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
            mode = camera.get(cv2.CAP_PROP_AUTOFOCUS)
            backend = int(camera.get(cv2.CAP_PROP_BACKEND))
            if backend == cv2.CAP_DSHOW and mode != 2:
                raise RuntimeError(f"DirectShow manual focus was not enabled (reported {mode:g})")
            if backend == cv2.CAP_MSMF and mode != 0:
                raise RuntimeError(f"Media Foundation manual focus was not enabled (reported {mode:g})")
            if not camera.set(cv2.CAP_PROP_FOCUS, args.focus):
                raise RuntimeError(f"Camera rejected focus value {args.focus}")
            print(f"Manual focus: requested {args.focus}, reported {camera.get(cv2.CAP_PROP_FOCUS):g}")
        print(f"Intrinsics: {INTRINSICS_PATH}")
        print(f"Tag image side: {outer_side_mm:g} mm; detected square: {detected_side_mm:g} mm")
        print("World origin: detected corner 0. X: 0->1, Y: 0->3, Z: X cross Y.")
        print("RPY describes the OpenCV camera optical frame in world coordinates.")
        print(f"S: save now. Q/Esc: save visible pose and quit. Output: {OUTPUT_PATH}")
        status_message = ""
        saved_in_session = False

        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera opened but did not return a frame")
            if (frame.shape[1], frame.shape[0]) != calibration.image_size:
                raise RuntimeError(
                    f"Camera returned {frame.shape[1]}x{frame.shape[0]}, "
                    f"but intrinsics require {width}x{height}"
                )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = [
                detection for detection in detector.detect(gray)
                if detection.tag_family == calibration.family.encode("ascii")
            ]
            lines = [f"Detected tags: {len(detections)} (requires exactly 1)"]
            pose = None
            if len(detections) == 1:
                detection = detections[0]
                corners = np.round(detection.corners).astype(np.int32)
                cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
                for index, (x, y) in enumerate(corners):
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
                    cv2.putText(frame, str(index), (int(x) + 7, int(y) - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                pose = estimate_camera_world_pose(
                    detection.corners, calibration, detected_side_mm
                )
                if pose is not None:
                    camera_xyz, camera_rotation, tag_rvec, error = pose
                    tag_translation = -camera_rotation.T @ camera_xyz.reshape(3, 1)
                    cv2.drawFrameAxes(frame, calibration.matrix, calibration.distortion,
                                      tag_rvec, tag_translation, detected_side_mm * 0.7, 2)
                    roll, pitch, yaw = rotation_to_rpy_degrees(camera_rotation)
                    lines = [
                        f"Tag ID: {detection.tag_id}  corner 0 = world origin",
                        f"Camera X (mm): {camera_xyz[0]:.1f}",
                        f"Camera Y (mm): {camera_xyz[1]:.1f}",
                        f"Camera Z (mm): {camera_xyz[2]:.1f}",
                        f"Camera RPY (deg): {roll:.1f}, {pitch:.1f}, {yaw:.1f}",
                        f"Reprojection error (px): {error:.2f}",
                    ]
                else:
                    lines.append("Pose could not be estimated from this view")
            elif len(detections) == 0:
                lines.append("Show one tag to the camera")
            else:
                lines.append("Show only one tag to fix the world origin")
            lines.append("S: save pose    Q/Esc: save visible pose and quit")
            if status_message:
                lines.append(status_message)
            cv2.imshow("Camera world location", draw_status(frame, lines))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if pose is None:
                    status_message = "Cannot save: show exactly one detectable tag"
                else:
                    camera_xyz, camera_rotation, _, error = pose
                    save_camera_world(
                        detection.tag_id, camera_xyz, camera_rotation, error,
                        calibration, outer_side_mm,
                    )
                    saved_in_session = True
                    status_message = f"Saved: {OUTPUT_PATH.name}"
                    print(f"Saved camera world pose: {OUTPUT_PATH}")
            if key in (ord("q"), 27):
                if pose is not None and not saved_in_session:
                    camera_xyz, camera_rotation, _, error = pose
                    save_camera_world(
                        detection.tag_id, camera_xyz, camera_rotation, error,
                        calibration, outer_side_mm,
                    )
                    print(f"Saved camera world pose: {OUTPUT_PATH}")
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
