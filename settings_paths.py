"""
사용자 설정 파일 위치 (순수 모듈 — Qt 무의존)
=============================================
장비(셀)마다 다른 사용자 설정은 앱 폴더의 `settings/` 한 곳에 모은다.
예전에는 코드 파일과 같은 맨 위 폴더에 흩어져 있어서, 무엇이 코드이고 무엇이
이 장비 전용 데이터인지 구분이 안 되고, 다른 PC 로 옮길 때 챙길 파일이 한눈에
보이지 않았다. `settings/` 는 gitignore 대상이다 (설명용 README.md 만 추적).

캘리브레이션 결과(`calibration_result.json` / `intrinsics.json`)는 세션 데이터와
함께 `data/session_*/` 에 그대로 둔다 — 여기서 다루지 않는다.

예전 위치(앱 폴더 맨 위)에만 파일이 있으면 처음 경로를 물을 때 한 번 옮긴다.
옮기기에 실패하면 예전 경로를 그대로 돌려준다 — 티칭 위치 같은 값을 잃는 것보다
예전 자리에서 계속 쓰는 편이 안전하기 때문이다.
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
SETTINGS_DIR = APP_DIR / "settings"

TEACH_POSES = "teach_poses.json"  # Home / 놓기 티칭 위치 (main.py)
GRASP_CONFIG = "grasp_config.json"  # 빈 픽킹 파지 설정 (bin_picking_tab.py)
BIN_BOX = "bin_box.json"  # 빈 픽킹 작업 볼륨 (bin_picking_tab.py)


def settings_path(name: str, settings_dir: Optional[Path] = None, legacy_dir: Optional[Path] = None) -> str:
    """`settings/<name>` 경로를 돌려준다. 폴더가 없으면 만들고, 예전 위치의 파일은 옮긴다.

    - 새 위치에만 있음 / 둘 다 없음 → 새 경로
    - 예전 위치에만 있음 → 새 위치로 옮긴 뒤 새 경로 (실패하면 예전 경로)
    - 둘 다 있음 → 새 경로를 쓰고, 예전 파일은 건드리지 않은 채 경고만 남긴다

    폴더 기본값은 호출 시점의 모듈 변수(SETTINGS_DIR / APP_DIR)를 읽는다 — 테스트가
    이 변수를 임시 폴더로 바꿔 실제 설정 파일을 건드리지 않게 하기 위해서다(tests/conftest.py).
    """
    settings_dir = Path(settings_dir if settings_dir is not None else SETTINGS_DIR)
    new = settings_dir / name
    old = Path(legacy_dir if legacy_dir is not None else APP_DIR) / name
    try:
        settings_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning(f"설정 폴더 생성 실패 ({settings_dir}): {e} — 예전 위치를 사용")
        return str(old)

    if old.exists():
        if new.exists():
            logger.warning(f"설정 파일이 두 곳에 있음: {new} 를 사용하고 {old} 는 무시합니다 (확인 후 지워도 됨)")
        else:
            try:
                shutil.move(str(old), str(new))
                logger.info(f"설정 파일 이동: {old} → {new}")
            except OSError as e:
                logger.warning(f"설정 파일 이동 실패 ({old} → {new}): {e} — 예전 위치를 계속 사용")
                return str(old)
    return str(new)
