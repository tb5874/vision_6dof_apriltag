# AprilTag 카메라 캘리브레이션과 6DoF

## 📄 [캘리브레이션 과정 PDF 보기](./apriltag_calibration.pdf)

AprilTag로 카메라 내부 파라미터를 보정하고, 태그와 카메라의 6DoF를 카메라 및 월드 좌표계에서 계산하는 프로젝트입니다.

## 실행 순서

```bash
uv sync
uv run python apriltag-calibration/calibrate.py --focus 280
uv run python apriltag-calibration/calibrate_total.py
uv run python apriltag-detection/detect.py --focus 280
uv run python camera-world-location/locate_camera.py --focus 280
uv run python camera-detection-apriltag/detect_world.py --focus 280
```

각 단계의 입력 파일과 사용법은 해당 폴더의 README에 설명되어 있습니다.
