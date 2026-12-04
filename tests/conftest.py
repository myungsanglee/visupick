"""pytest 공용 설정 — Qt 위젯을 쓰는 테스트를 위한 오프스크린 QApplication.

위젯 렌더(오버레이 그리기 순서 등)는 순수 함수로는 검증할 수 없어 실제 위젯이
필요하다. 디스플레이 없이 돌도록 QT_QPA_PLATFORM=offscreen 을 강제한다.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """테스트가 앱(VisuPickApp)을 띄워도 실제 settings/ 의 티칭 위치·파지 설정을
    읽거나 덮어쓰거나 옮기지 않도록, 설정 폴더와 예전 위치를 임시 폴더로 바꾼다."""
    import settings_paths

    monkeypatch.setattr(settings_paths, "SETTINGS_DIR", tmp_path / "settings")
    monkeypatch.setattr(settings_paths, "APP_DIR", tmp_path / "legacy")
