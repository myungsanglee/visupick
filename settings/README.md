# settings/ — 장비(셀)별 사용자 설정

이 폴더의 JSON 파일은 **이 로봇 셀에서만 맞는 값**이라 GitHub 에 올리지 않는다 (`.gitignore`, 이 README 만 추적).
파일은 앱에서 해당 값을 저장할 때 자동으로 만들어진다. 경로는 [settings_paths.py](../settings_paths.py) 한 곳에서 정한다.

| 파일 | 내용 | 만드는 곳 |
|---|---|---|
| `teach_poses.json` | Home / 놓기 티칭 위치 (Cartesian `x y z a b c` + 관절 `a1~a6`) | 로봇 연결 시 / Home·놓기 재설정 버튼 ([main.py](../main.py)) |
| `grasp_config.json` | 빈 픽킹 파지 규칙 (위치 방식, 접근 자세, Z 회전 제한 등) | 빈 픽킹 탭 "⚙ Grasp 설정" ([bin_picking_tab.py](../bin_picking_tab.py)) |
| `bin_box.json` | 빈 픽킹 작업 볼륨 (base 좌표계 상자) | 빈 픽킹 탭 Bin Box 설정 ([bin_picking_tab.py](../bin_picking_tab.py)) |

- **다른 PC 로 옮길 때:** 카메라·로봇 설치가 그대로면 이 폴더를 통째로 복사하면 된다.
  캘리브레이션 결과(`calibration_result.json` / `intrinsics.json`)는 여기가 아니라 `data/session_*/` 에 있다.
- **티칭 위치 주의:** `teach_poses.json` 은 저장 당시의 Tool / Base 번호 기준이다. Tool/Base 를 바꾸면 다시 티칭한다.
- **예전 위치:** 예전에는 이 파일들이 앱 폴더 맨 위에 있었다. 그 자리에 파일이 남아 있으면 앱이 처음 실행될 때 이 폴더로 자동으로 옮긴다.
