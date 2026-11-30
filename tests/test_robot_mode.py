"""로봇 운전 모드 인식 → AUT 속도 50% 상한 (RobotControlMixin._refresh_mode_display).

2026-08-28 리팩터링(9a67e62)에서 _refresh_mode_display 를 믹스인으로 옮기며
normalize_robot_mode import 가 빠졌다. 그 NameError 를 `except Exception: return` 이
삼켜서 모든 로봇 탭이 모드를 '?' 로 알았고 → AUT 에서도 속도 상한이 걸리지 않았다.
네 탭 모두가 모드를 실제로 읽고, AUT/EXT 에서 상한이 걸리는지 확인한다.
"""

import pytest

ROBOT_TABS = ("bin_picking_tab", "cad_matching_tab", "surface_tracking_tab", "verification_tab")


class ModeRobot:
    def __init__(self, raw):
        self.raw = raw

    def read_variable(self, name):
        assert name == "$MODE_OP"
        return self.raw


@pytest.fixture(scope="module")
def win(qapp):
    import main as M

    w = M.VisuPickApp()
    yield w
    w.robot = None


@pytest.mark.parametrize("tab", ROBOT_TABS)
@pytest.mark.parametrize(
    "raw, mode, capped, label",
    [
        ("#AUT", "AUT", 50, "자동 운용"),
        ("#EX", "EX", 50, "자동 운용"),
        ("#T1", "T1", 100, "수동"),
    ],
)
def test_mode_is_read_and_auto_caps_speed(win, tab, raw, mode, capped, label):
    t = getattr(win, tab)
    win.robot = ModeRobot(raw)
    t._refresh_mode_display()
    assert t._current_mode == mode
    assert t._effective_speed(100) == capped
    assert label in t.mode_label.text()


def test_read_failure_logged_once_not_silently(win, caplog):
    class Broken:
        def read_variable(self, name):
            raise ConnectionError("끊김")

    t = win.bin_picking_tab
    win.robot = Broken()
    t._mode_poll_error_logged = False
    with caplog.at_level("WARNING"):
        for _ in range(3):  # 2초 폴링이 세 번 연속 실패
            t._refresh_mode_display()
    assert sum("$MODE_OP" in r.getMessage() for r in caplog.records) == 1
