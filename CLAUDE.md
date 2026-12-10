# CLAUDE.md

이 파일은 Claude Code(claude.ai/code)가 이 저장소에서 작업할 때 참고하는 가이드다.

## 이 프로젝트는

**VisuPick** — KUKA 로봇(KRC5 + KSS 8.7)과 Zivid / RealSense 3D 카메라로 3D 비전 기반 빈 픽킹을 수행하는 단일 PySide6 데스크탑 앱. 하나의 GUI가 전체 워크플로우를 담당한다: 데이터 수집 → hand-eye calibration → 검증 → 빈 픽킹 / CAD 6D 자세 매칭 / 표면 추적.

UI 문자열, 코드 주석, `docs/` 학습 문서는 모두 **한국어**다 — 새로 추가하는 사용자 노출 문자열과 주석도 한국어로 맞춘다.

## 명령어

```bash
source venv/bin/activate       # venv/ 는 gitignore 대상이지만 로컬에 존재
pip install -r requirements.txt
python main.py                 # 유일한 진입점 — GUI 실행
```

**순수 모듈에는 pytest 테스트가 있다** — `venv/bin/python -m pytest tests/ -q` (하드웨어 불필요). 대상: `calibration.py`(변환 왕복·CalibrationContext), `opening_analysis.py`(합성 OBB·격자), `cad_registration.py`(합성 장면 정합·자세 변환), `line_tracking.py`(합성 선), `settings_paths.py`(설정 파일 위치·예전 위치 이전), `handeye_v2.py`(정답 X·Y 를 아는 합성 데이터 — 렌더링한 가상 세션으로 로드~CLI 까지 끝-대-끝 포함, `tests/handeye_synth.py`). **순수 모듈을 수정하면 반드시 pytest 를 돌린다.** GUI/로봇/카메라 쪽은 여전히 수동 확인이다 (실제 하드웨어 또는 SDK 스텁) — 그쪽엔 CI/빌드 단계가 없다고 가정할 것.

## 아키텍처 — 큰 그림

아래의 파일 간 관계를 이해하는 것이 생산성의 지름길이다:

**공유 상태는 한 곳에 있다.** [main.py](main.py)의 `VisuPickApp(QMainWindow)`이 유일한 `self.robot`(`KUKARobot`), `self.camera`(`BaseCamera`), `self.calib`(`CalibrationContext` — 캘리브레이션 행렬/모드와 cam↔base 좌표 변환)을 소유한다. 탭은 [vision_tab_mixin.py](vision_tab_mixin.py)의 `VisionTabMixin` 프로퍼티(`T_calib`/`calib_mode`)로 캘리브레이션을 **읽기만** 하며, 어느 탭에서 로드하든 모든 탭에 적용된다 (탭 로컬 복사본 금지 — 대입하면 AttributeError). `VisionTabMixin` 은 그 외에도 비전 탭 공통 골격을 소유한다: `_capture`(카메라 캡처 골격 — 탭은 `_on_capture` 훅만 구현, 법선이 필요 없는 탭은 `CAPTURE_READS_NORMALS = False`), `_switch_view`(탭은 `self._view_pages` 목록만 선언), `_render_tcp_visualization`(그리퍼 접근 자세 3D 시각화 — 탭은 `_tcp_viz_origin` 훅만 구현). 로봇 모드 라벨(`_refresh_mode_display`)은 `RobotControlMixin` 공용이다. **이 공통 골격을 다시 탭에 복붙하지 말 것.** 모든 탭을 생성할 때 *자기 자신*을 `main_window`로 넘기므로, 탭은 `self.main.robot` / `self.main.camera`로 하드웨어에 접근한다 — 탭이 연결을 직접 소유하지 않는다. 연결/해제 버튼도 탭이 아니라 메인 윈도우에 있다.

**탭 5개, 믹스인 2개:**
- [main.py](main.py)에 `DataCollectionTab`과 `VerificationTab`이 정의됨 (둘 다 `ImageViewerMixin` 사용).
- `BinPickingTab`([bin_picking_tab.py](bin_picking_tab.py)), `CADMatchingTab`([cad_matching_tab.py](cad_matching_tab.py)), `SurfaceTrackingTab`([surface_tracking_tab.py](surface_tracking_tab.py)), 그리고 `VerificationTab`(main.py — 계산한 체커보드 타겟으로 이동)은 모두 [robot_control_mixin.py](robot_control_mixin.py)의 `RobotControlMixin`을 상속한다. 이 믹스인이 *공유* 로봇 모션 기능을 제공한다: 단일 이동(`_execute_move` 한 벌 — 탭은 목표만 `_move_target()` / `_move_target_label()` 훅으로 정한다. 기본은 `self.target_pose`), 시퀀스 큐, Z 안전 한계, AUT 속도 상한, `Space` 키 비상정지, **모션 잠금**(`_check_motion_allowed` — 모든 모션 진입점에서 호출하고, 탭이 `_motion_blocked_reason()` 을 오버라이드해 상황을 추가한다. 예: SAM3 실시간 검출 중. 버튼 비활성화는 보조일 뿐 하드 가드가 본체이고, 비상정지 계열은 절대 잠그지 않는다).

  믹스인은 **동작뿐 아니라 레이아웃도 소유한다** — `_build_move_group()`(`로봇 이동 제어` 그룹박스 통째로), `_build_seq_group()`(`시퀀스 큐` 그룹박스 통째로), 그리고 하위 빌더 `_build_move_settings_rows` / `_build_move_button` / `_build_home_row` / `_build_place_row` / `_build_vacuum_row` / `_build_safety_rows`. 빈 픽킹·CAD 매칭 탭의 `_init_ui` 는 앞의 두 빌더를 부르는 두 줄이 전부고, 구성이 다른 표면 추적 탭(`실행 제어` 그룹)과 검증 탭(`로봇 이동 (타겟 확인)` 그룹 — 진공·픽·시퀀스 없음, 이동 버튼은 아래 `[캡처][타겟 위치 계산]` 줄)은 하위 빌더만 골라 쓴다. 믹스인 코드는 탭마다 없는 위젯이 있을 수 있음을 전제로 `_enable_if_present` 같은 getattr 가드를 쓴다.

  **이 탭들의 로봇 안전/모션 동작도, 버튼 배치·스타일도 탭별이 아니라 믹스인 한 곳에서 수정한다** — 탭에 패널 UI 코드를 다시 복붙하면 예전처럼 탭마다 배치가 어긋난다.

**카메라 추상화 (GUI를 안 건드리고 카메라 추가):** [base_camera.py](base_camera.py)의 `BaseCamera(ABC)`가 인터페이스이고, [camera_factory.py](camera_factory.py)의 `_REGISTRY`(이름 → 모듈 경로 → 클래스명)가 `create_camera()` 호출 시점에만 해당 SDK를 지연 임포트한다 (SDK가 없어도 앱 시작이 깨지지 않음). 카메라 추가 방법: `BaseCamera` 구현 → `_REGISTRY`에 등록 → GUI 콤보에 자동 노출. 구현체: [zivid_camera.py](zivid_camera.py), [realsense_camera.py](realsense_camera.py), [percipio_camera.py](percipio_camera.py).

**공유 뷰 위젯은 중립 모듈에 있다 (탭이 탭을 import 하지 않게):** 2D 이미지 라벨은 [image_view.py](image_view.py)(`ZoomableImageLabel` 베이스 + `DraggableImageLabel` 드래그-ROI), 3D 포인트클라우드 뷰는 [pointcloud_view.py](pointcloud_view.py)(`PointCloudView3D`). 세 탭이 모두 여기서 import 한다 (CAD 탭은 `PointCloudView3D`를 scene/CAD/cluster 3개 인스턴스로 씀). 뷰를 고칠 땐 탭이 아니라 이 모듈을 고친다. (표면 추적 탭 전용 `ClickPointImageLabel`은 아직 그 탭에 로컬.)

**알고리즘은 순수 모듈, 탭은 UI 래퍼** — Qt 독립이라 앱 없이 단독 테스트/튜닝 가능:
- [opening_analysis.py](opening_analysis.py): 여는 방향/OBB 분석.
- [cad_registration.py](cad_registration.py): CAD 정합 전체 (FPFH+RANSAC/FGR 전역 정합, ICP 정밀화, 멀티 인스턴스, PPF 학습·매칭, 평면 제거, DBSCAN, `object_pose_to_tcp`). CAD 탭은 위젯 값을 읽어 호출만 한다.
- [line_tracking.py](line_tracking.py): 표면 추적 선 검출 (`detect_line`/`trace_path_on_skeleton`/`sample_path_by_3d_distance`).
- [cycle_timer.py](cycle_timer.py): 연속 픽 **사이클 시간** 측정 — `CycleTimer` 가 캡처/검출/판단/로봇 4단계 시간과 평균·최소·최대·시간당 개수를 낸다. 경계(`start_cycle`/`mark`/`finish_cycle`)는 빈 픽킹 탭 `_auto_step`/`_auto_after_pick` 이 찍는다. 비상정지로 멈춘 시간은 `RobotControlMixin` 이 `_cycle_paused_secs` 로 재서 로봇 단계에서 빼고, SAM3 첫 로드가 낀 사이클은 warmup 으로 통계에서 뺀다. `CycleCsvLog` 가 사이클마다 한 줄씩 `data/cycle_logs/cycle_*.csv`(utf-8-sig, 실행 조건 열 포함)에 바로 쓰고, 기록 실패는 연속 픽을 멈추지 않는다. 시계 주입식이라 가짜 시계로 테스트한다.
- [tracking.py](tracking.py): **객체 추적** — 검출 결과에 `track_id` 를 붙여 프레임 사이로 이어 붙인다. `ObjectTracker` 인터페이스 아래 **3종** — `SortTracker`(1단계 연관, 비교 기준), `ByteTrackTracker`(2단계 연관: 고신뢰 → 저신뢰), `BotSortTracker`(+ GIoU, CMC 옵션, **ReID 제외** — 기본값) — 와 `create_tracker(name)` 팩토리. 셋 다 칼만 + 헝가리안 할당을 공유하고 **연관 전략만 다르다**. **검출기 비종속** — 입출력이 `object_detector` 의 검출 표준 포맷이라 SAM3·RF-DETR·앞으로 추가될 검출기 모두에서 동작한다. 새 의존성 없음(scipy 헝가리안 할당). ⚠️ **roboflow/trackers 는 설치 금지** — numpy>=2 요구가 SAM3(numpy<2)와 충돌하고 opencv-contrib 를 깨뜨린다 (requirements.txt 참고).

[opening_analysis.py](opening_analysis.py) 상세: `obb_from_mask`, `opening_weight_map`, `opening_from_weight`(seam/brightness 공통), `opening_from_grid`(투명 케이스 내부 격자 비대칭 — 가로로 긴 케이스), `opening_from_hinge`(네 변 중 **본체 색에서 가장 벗어난 변**(투명/금속 힌지)을 골라 반대쪽을 여는 방향으로 — **정사각형 케이스**처럼 경우의 수가 4가지일 때. 나머지 셋은 여는 축이 OBB 단축 고정이라 못 쓴다. 판별은 **색(Lab a\*b\*)과 밝기(L) 두 단서를 모두 계산해 1·2등 격차가 큰 쪽을 자동 채택** — 분홍 케이스는 색으로, 검은 케이스는 밝기로 갈린다. 한 단서만 쓰면 다른 제품에서 정반대 답이 나온다. 히스토그램 상관 기반 대안 2종은 실측에서 동점이 되어 제거했다, 모듈 상단 주석 참고), `debug_show_*`(개발용 cv2.imshow — `VISUPICK_OPENING_DEBUG=1 python main.py` 로 켜면 '여는 방향' 계산 과정을 객체별로 띄운다. **cv2.putText 는 한글을 못 그리므로 디버그 창 글자는 ASCII 로 쓸 것**). 탭의 `_detect_obb`/`_detect_opening`은 위젯 값을 읽어 이 함수들을 호출하는 UI 래퍼이고, **방식별 분기는 탭의 `_compute_opening()` 한 곳**에만 둔다 (일괄 계산과 연속 픽 자동 선택이 같은 경로를 쓰도록 — 예전에 갈라져서 버그가 났다). 알고리즘 상세는 [docs/bin_picking.md](docs/bin_picking.md) §3.3/§3.4.

**KUKA 통신은 2계층** ([kuka_robot.py](kuka_robot.py)):
- `C3BridgeClient` — **TCP 포트 7000** 위의 저수준 C3Bridge / KukaVarProxy 프로토콜 (`read_variable` / `write_variable` / `send_motion`).
- `KUKARobot` — 그 위의 고수준 API: `get_tcp_position()`, **20슬롯 모션 큐**(`add_move_ptp` / `add_move_lin` / `..._rel`은 슬롯 번호 반환, `move_ptp` / `move_lin`은 블로킹 편의 래퍼), `emergency_stop`, `safety_pause/resume`, `set_speed`, `clear_queue`, 그리고 **진공 그리퍼 제어**(`set_vacuum` / `vacuum_blow` / `vacuum_release` — C3Bridge가 `$OUT` 직접 쓰기를 거부하므로 `robo_vac_*` 변수 + 트리거로 KRL이 대신 적용).
- 로봇 쪽에서는 [krl/ext_move.src](krl/ext_move.src)(`+ ext_move.dat`)가 그 큐를 처리하는 KRL 프로그램으로 돈다. Python이 큐에 넣고, KRL이 실행한다. 큐 깊이, 모션 타입(PTP/LIN), 비상정지 `RESUME` 인터럽트, 진공 인터럽트(83)는 **`KUKARobot`과 `ext_move.src` 사이의 계약**이다 — 반드시 양쪽을 함께 수정한다.

**캘리브레이션은 순수/Qt 독립** ([calibration.py](calibration.py)) — 단독으로 분석해도 안전하다. 핵심 함수: `load_legacy_observations` + `solve_hand_eye_legacy`(= `compute_hand_eye` 의 로드/풀이 — GUI 가 쓰는 **legacy** 방식, 동작 변경 금지), `tcp_to_homogeneous` / `homogeneous_to_tcp`(KUKA ABC 오일러 ↔ 4×4), `compute_hand_eye`(OpenCV 5개 방법 실행 → 비선형 정밀화 → greedy outlier 제거, 가장 일관성 좋은 결과 선택), `estimate_pose_from_pointcloud`(Zivid 경로) + `solvePnP` fallback(RealSense 경로), `compute_approach_pose`(그리퍼가 **Tool +Z** 방향으로 접근한다고 가정), `save/load_calibration_result`.

**Hand-eye v2** ([handeye_v2.py](handeye_v2.py), 순수 모듈 + CLI [tools/handeye_calib.py](tools/handeye_calib.py)) — legacy 와 별개의 새 계산 경로. X(eye_to_hand: base←cam)와 Y(TCP←board)를 원시 관측(2D 코너 px / point cloud 코너 mm)에 **함께** 맞추고(모델 P_ik = X⁻¹·M_i·Y·p_k, M_i = A_i 또는 A_i⁻¹), 정확도는 **leave-one-out**(빠진 포즈)으로만 잰다. greedy 이상치 제거 없음. 소스 3종(pnp/depth/hybrid) 교차 평가 → 판정, bootstrap 불확도, 진단(포즈 다양성·PnP vs depth·스케일·K vs point cloud), `--opencv-baseline`(정밀화 없는 OpenCV `calibrateHandEye` 를 같은 LOO 로 채점한 비교 기준선). `--final-source` 를 줄 때만 `calibration_result.json` 을 쓴다(기존 키 유지 + `.legacy.json` 백업). 단 그 소스가 미수렴·LOO 상식선(3D 10 mm / 2D 10 px) 초과·`--no-loo` 면 **저장 거부**(`save_blockers`, `--force` 로만 저장)하고, 모든 소스가 상식선을 넘으면 판정을 '모드 확인'으로 바꾼다(`check_mode_suspect` — 모드가 틀리면 LOO 가 수십 mm 인데도 multi-start 는 '수렴'할 수 있다). `--mode` 생략 시 근거 없으면 eye_to_hand + 경고. GUI 미연동(계산 수십 초). 계산 함수는 BLAS 스레드 1개로 제한해 돈다(`_single_thread` — 48코어에서 작은 행렬 반복 시 멀티스레드가 오히려 느림). 상세: [docs/hand_eye_calibration.md](docs/hand_eye_calibration.md) 7장.

**객체 검출기도 카메라처럼 추상화** ([object_detector.py](object_detector.py)) — 카메라(`base_camera`)와 같은 발상으로, 검출 로직을 Qt 독립 모듈로 분리했다. 인터페이스 `ObjectDetector` 아래 `RFDetrDetector`(외부 `detector.py` RF-DETR 래퍼)와 `Sam3Detector`(Meta 공식 SAM 3 텍스트 프롬프트)가 있고, 둘 다 `detect(image_bgr, conf, ...) → (detections, infer_ms)` 를 구현한다(표준 포맷 `[{bbox, confidence, class_id, class_name, (mask)}]`). 무거운 모델은 첫 `detect()` 때 1회 로드·캐싱, 실패는 `DetectorUnavailable`/`DetectorError` 예외. GPU 메모리 부족은 `raise_if_gpu_oom()` 이 `DetectorOutOfMemory`(DetectorError 하위, nvidia-smi 로 GPU 점유 프로세스를 담은 안내문)로 바꿔 올리고 탭 `_show_detector_error()` 가 'GPU 메모리 부족' 다이얼로그로 띄운다 — 새 검출기도 로드/추론 except 에서 이 헬퍼를 부를 것. [bin_picking_tab.py](bin_picking_tab.py)의 `_detect`/`_detect_sam3`는 얇은 UI 래퍼(위젯 값 읽기·상태표시·에러 다이얼로그)일 뿐이다. 환경변수 `RFDETR_DETECTOR_DIR`(detector.py 경로)·`RFDETR_MODEL_PATH`(`.engine`/`.onnx`)·`SAM3_MODEL_DIR`(SAM3 repo)로 설정. 없어도 앱은 정상 시작하고 해당 검출 버튼만 안내 에러. 클래스 매핑은 탭의 `RFDETR_CLASSES`, seg 마스크는 있으면 자동 활용.

## 규칙 & 함정

- **캘리브레이션 방식은 카메라 종류를 따라간다**: Zivid → `pointcloud`, RealSense → `pnp`, `compare`는 자동 선택. 한 경로만 하드코딩하지 말 것.
- **좌표/단위:** 위치는 mm, 각도는 KUKA `A B C` 오일러 도(deg). 동차 변환은 4×4 numpy. 변환은 반드시 `calibration.py` 헬퍼로만 한다.
- **사용자 세션 데이터**는 `data/session_*/pose_NNN/`에 쌓인다 (gitignore 대상). `calibration_result.json` / `intrinsics.json`(세션 폴더 안), `data/cycle_logs/`(연속 픽 사이클 시간 CSV)도 gitignore 대상 — 생성 산출물은 절대 커밋하지 않는다.
- **장비(셀)별 사용자 설정**은 `settings/` 한 곳에 모은다 — `teach_poses.json`(Home·놓기 티칭 위치) / `grasp_config.json` / `bin_box.json`. 경로는 [settings_paths.py](settings_paths.py) 의 `settings_path()` 로만 얻는다 (예전 위치인 앱 폴더 맨 위에 남은 파일은 첫 실행 때 자동 이동). `settings/` 는 gitignore 대상이고 `settings/README.md` 만 추적한다. 새 설정 파일을 추가할 때도 이 모듈에 이름을 등록할 것 — 탭에서 `__file__` 기준 경로를 직접 만들지 말 것. 테스트는 `tests/conftest.py` 가 설정 폴더를 임시 폴더로 바꿔 실제 파일을 건드리지 않는다.
- 알고리즘 심층 문서(한국어)는 [docs/](docs/)에 있다: `hand_eye_calibration.md`, `bin_picking.md`, `cad_matching.md`, `kuka_communication.md`. **알고리즘을 수정하기 전에 해당 문서를 먼저 읽는다.** 과거에 겪은 문제·원인·해결은 [docs/troubleshooting.md](docs/troubleshooting.md) 에 모여 있다 — 이상한 줄(예: KRL `WAIT SEC 0`)을 지우기 전에 먼저 확인하고, **버그·장애를 해결하면 같은 작업 안에서 사례를 추가한다**(증상→원인→진단→해결→검증→교훈, 맨 위 표에도 한 줄).
- **문서 작성 규칙** (docs/ 학습 문서):
  - **이 분야를 처음 접하는 개발자** 기준으로 쓴다: 모든 도메인 용어(법선, 정합, PTP, descriptor…)는 첫 등장에서 정의하고, 코드가 "무엇을 하는지"만이 아니라 **왜 그렇게 작성했는지**를 설명하고, 핵심 수식은 결과만 제시하지 말고 유도하고, 개념마다 구체적인 `file:line` 코드 참조를 연결한다. 로봇/비전 배경이 전혀 없는 독자가 문서 + 코드만으로 흐름을 따라갈 수 있어야 한다.
  - **문서가 설명하는 코드를 수정하면, 같은 작업 안에서 그 문서도 갱신한다** — UI 흐름, 계약(KRL 변수, I/O 매핑), 알고리즘 파라미터, 함수명 등. **낡은 문서는 버그로 취급한다.**
