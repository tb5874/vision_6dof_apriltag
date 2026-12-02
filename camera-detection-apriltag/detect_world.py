"""Detect AprilTags and show each tag's pose in saved world coordinates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
from pupil_apriltags import Detector


HERE = Path(__file__).resolve().parent
WORLD_PATH = HERE.parent / "camera-world-location" / "camera_world.txt"
sys.path.insert(0, str(HERE.parent / "camera-world-location"))
from locate_camera import (  # noqa: E402
    DETECTED_SIDE_FRACTION,
    UNIT_CORNERS,
    Calibration,
    open_camera,
    read_inputs,
    rotation_to_rpy_degrees,
)


@dataclass(frozen=True)
class CameraWorld:
    xyz_mm: np.ndarray
    rotation: np.ndarray  # R_world_camera: camera optical frame to world frame
    reference_tag_id: int


def read_camera_world(path: Path, calibration: Calibration, outer_side_mm: float) -> CameraWorld:
    if not path.is_file():
        raise RuntimeError(f"Camera world pose not found: {path}. Save it with locate_camera.py first.")
    lines = path.read_text(encoding="utf-8").splitlines()
    values = {}
    for line in lines:
        if ": " in line:
            key, value = line.split(": ", 1)
            values[key] = value
    try:
        if values["world_origin"] != "detected tag corner 0":
            raise ValueError("unsupported world origin")
        if values["camera_frame"] != "OpenCV optical frame (X right, Y down, Z forward)":
            raise ValueError("unsupported camera frame")
        if (
            int(values["image_width_px"]), int(values["image_height_px"])
        ) != calibration.image_size:
            raise ValueError("image size differs from camera_intrinsics.txt")
        if not np.isclose(float(values["tag_image_side_mm"]), outer_side_mm, atol=1e-4):
            raise ValueError("tag_size.txt changed since camera_world.txt was saved")
        xyz = np.array(
            [float(values[f"camera_{axis}_mm"]) for axis in "xyz"], dtype=np.float64
        )
        row_start = lines.index("rotation_matrix_world_camera:") + 1
        rotation = np.array(
            [[float(value) for value in line.split()] for line in lines[row_start:row_start + 3]],
            dtype=np.float64,
        )
        reference_tag_id = int(values["reference_tag_id"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Invalid camera_world.txt: {exc}") from exc
    if (
        xyz.shape != (3,) or rotation.shape != (3, 3)
        or not np.isfinite(xyz).all() or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
    ):
        raise RuntimeError("camera_world.txt contains an invalid camera pose")
    return CameraWorld(xyz, rotation, reference_tag_id)


def estimate_tag_world_pose(
    corners: np.ndarray,
    calibration: Calibration,
    camera_world: CameraWorld,
    detected_side_mm: float,
) -> tuple[np.ndarray, tuple[float, float, float], float] | None:
    """Return tag center XYZ (mm), tag RPY (deg), and reprojection error (px)."""
    object_corners = UNIT_CORNERS * detected_side_mm
    try:
        _, rotations, translations, errors = cv2.solvePnPGeneric(
            object_corners,
            corners.astype(np.float32),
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
    error, rvec, tag_corner_in_camera = min(candidates, key=lambda item: item[0])
    tag_to_camera, _ = cv2.Rodrigues(rvec)
    tag_center_in_tag = np.array([detected_side_mm / 2, detected_side_mm / 2, 0])
    tag_center_in_camera = tag_to_camera @ tag_center_in_tag + tag_corner_in_camera.ravel()
    tag_center_in_world = camera_world.rotation @ tag_center_in_camera + camera_world.xyz_mm
    tag_to_world = camera_world.rotation @ tag_to_camera
    return tag_center_in_world, rotation_to_rpy_degrees(tag_to_world), error


def render_view(frame: np.ndarray, rows: list[str]) -> np.ndarray:
    panel_height = max(90, 62 + 27 * len(rows))
    panel = np.full((panel_height, frame.shape[1], 3), 28, dtype=np.uint8)
    header = "Tag world pose: X,Y,Z in mm; R,P,Y in degrees"
    cv2.putText(panel, header, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (255, 255, 255), 1, cv2.LINE_AA)
    for index, row in enumerate(rows):
        cv2.putText(panel, row, (10, 55 + 27 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.47, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((frame, panel))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--focus", type=int, help="Set manual focus, e.g. --focus 280")
    args = parser.parse_args()

    calibration, outer_side_mm = read_inputs()
    camera_world = read_camera_world(WORLD_PATH, calibration, outer_side_mm)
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
        print(f"World origin: tag ID {camera_world.reference_tag_id}, corner 0")
        print(f"Camera world pose: {WORLD_PATH}")
        print("Q/Esc: quit. Keep the camera fixed after saving camera_world.txt.")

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
            detections = sorted(
                (d for d in detector.detect(gray)
                 if d.tag_family == calibration.family.encode("ascii")),
                key=lambda d: d.tag_id,
            )
            rows = []
            for detection in detections:
                corners = np.round(detection.corners).astype(np.int32)
                cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
                center = tuple(np.round(detection.center).astype(int))
                cv2.putText(frame, str(detection.tag_id), center, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)
                pose = estimate_tag_world_pose(
                    detection.corners, calibration, camera_world, detected_side_mm
                )
                if pose is None:
                    rows.append(f"ID{detection.tag_id}: pose unavailable")
                    continue
                xyz, (roll, pitch, yaw), error = pose
                rows.append(
                    f"ID{detection.tag_id} X:{xyz[0]:.1f} Y:{xyz[1]:.1f} Z:{xyz[2]:.1f} "
                    f"R:{roll:.0f} P:{pitch:.0f} Y:{yaw:.0f} e:{error:.2f}"
                )
            if not rows:
                rows = ["No AprilTag detected"]
            cv2.imshow("AprilTag world pose", render_view(frame, rows))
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
