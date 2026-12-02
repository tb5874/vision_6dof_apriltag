[ setup ]

uv sync

[ april tag ]

tagStandard41h12는 태그의 한 종류(family)

Standard
	AprilTag의 표준형 배치
41
	태그가 정보를 표현하는 데 쓰는 41개의 비트 칸이 있다는 뜻
	태그 크기가 41×41픽셀이라는 뜻은 아님
h12
	서로 다른 태그의 비트 패턴이 최소 12칸 이상 다르게 설계됐다는 뜻
	일부 칸이 흐리거나 잘못 읽혀도 태그 ID를 구별하는 데 도움이 됨

[ get apriltag ]

git clone --filter=blob:none --sparse https://github.com/AprilRobotics/apriltag-imgs.git apriltag-assets
cd apriltag-assets
MSYS_NO_PATHCONV=1 git sparse-checkout set --no-cone /tagStandard41h12/ /tag_to_svg.py
ls tagStandard41h12/tag41_12_00000.png tag_to_svg.py
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00000.png ./tag41_12_00000.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00001.png ./tag41_12_00001.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00002.png ./tag41_12_00002.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00003.png ./tag41_12_00003.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00004.png ./tag41_12_00004.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00005.png ./tag41_12_00005.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00006.png ./tag41_12_00006.svg --size=30mm
uv run --with pillow python ./apriltag-assets/tag_to_svg.py ./apriltag-assets/tagStandard41h12/tag41_12_00007.png ./tag41_12_00007.svg --size=30mm

[ how to use ]

uv run python apriltag-calibration/calibrate.py --focus 280
	data_output 폴더에 저장
	4 x 2 태그 사용
	space 로 저장
	c 로 계산 ( 15장 이상 )

uv run python apriltag-calibration/calibrate_total.py
	data_calibration 폴더에 숫자로 폴더 추가
	전체 데이터를 사용하여 calibration 진행
	camera_intrinsics.txt 결과물 산출
	tag_size.txt 에 실제 태그 사이즈 기입
	
uv run python apriltag-detection/detect.py --focus 280
	상위 캘리브레이션 결과를 사용하여 카메라기준
	april tag 의 6 dof 측정 수행

uv run python camera-world-location/locate_camera.py --focus 280
	world zero 에 set 한 april tag로 부터 카메라 6 dof 추정

uv run python camera-detection-apriltag/detect_world.py --focus 280
	apriltag 의 world 6 dof 추정