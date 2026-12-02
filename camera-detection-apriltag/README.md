# AprilTag 월드 자세 검출

`camera-world-location/camera_world.txt`에 저장된 카메라 자세와
`apriltag-calibration/data_calibration/`의 `camera_intrinsics.txt`,
`tag_size.txt`를 읽습니다. 각 태그의 네 모서리로 카메라 기준 자세를 구한 뒤
월드 좌표로 변환합니다. 판 전체가 함께 보여야 할 필요는 없습니다.

```bash
uv run python camera-detection-apriltag/detect_world.py --focus 280
```

카메라 초점을 변경하지 않으려면 `--focus 280`을 생략합니다. 다른 카메라는
`--camera-index 1`처럼 지정합니다. `Q` 또는 Esc로 종료합니다.

영상 아래에는 **검출된 태그마다 한 줄씩** 태그 중심의 월드 좌표
X·Y·Z(mm)와 월드 기준 RPY(도)를 표시합니다. 월드 원점은
`camera_world.txt`를 만들 때 기준으로 삼은 태그의 **모서리 0번**입니다.
현재 파일에는 기준 태그 ID도 기록돼 있습니다. 같은 태그가 계속 같은
자리에 있으면 그 태그 중심은 대략 `(검출 사각형 한 변/2,
검출 사각형 한 변/2, 0)` mm가 되어야 합니다.

카메라를 움직였거나 초점·줌·해상도를 바꿨다면 저장된 카메라 월드 자세를
다시 구해야 합니다. `tag_size.txt`는 휴대폰 화면에 실제 표시된 태그 이미지
전체 한 변의 mm 값입니다. 태그 크기가 다르면 월드 위치의 mm 값도 틀립니다.
