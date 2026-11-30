"""검증 탭 '타겟으로 이동' — 빈 픽킹 '선택 위치로 이동'과 같은 함수를 쓴다.

배경: 검증 탭은 체커보드 0번 코너의 로봇 좌표를 계산만 하고, 로봇을 거기로 보내는 버튼이
없었다. 빈 픽킹 탭의 '선택 위치로 이동'(_execute_move)을 그대로 쓰도록, 빈 픽킹·CAD 탭에
한 벌씩 있던 그 함수를 RobotControlMixin 으로 올리고 검증 탭이 믹스인을 상속하게 했다.

이 파일이 확인하는 것 (하드웨어 없이 가짜 로봇으로):
  1) 세 탭이 이동 함수를 한 벌만 공유 — 복붙 사본이 다시 생기면 실패
  2) 검증 탭: 계산 전에는 못 움직이고, 계산하면 버튼이 켜지고, 새 캡처는 다시 끈다
  3) '표면 위 여유'는 Tool +Z 반대(표면에서 물러나는 방향)로, 회전은 그대로
  4) 법선을 못 구하면 '수직 접근 자세'를 고를 수 없다
  5) 실제로 큐에 들어가는 모션(단일 / 접근·목표·철수)과 Z 안전 한계 차단
  6) 빈 픽킹·CAD 탭의 기존 이동은 그대로 동작
"""

import numpy as np
import pytest

from calibration import tcp_to_homogeneous

# 현재 TCP — Tool +Z 가 base -Z(아래)를 향하는 자세 (KUKA ABC = 0, 0, 180)
CUR_TCP = {"x": 0.0, "y": 0.0, "z": 500.0, "a": 0.0, "b": 0.0, "c": 180.0}
CORNER_BASE = np.array([400.0, 50.0, 20.0])  # 체커보드 0번 코너 (base, mm)
NORMAL_UP = np.array([0.0, 0.0, 1.0])  # 체커보드 면의 바깥 법선 (위)


class FakeRobot:
    def __init__(self):
        self.sent = []  # ("lin"|"ptp", x, y, z, a, b, c)
        self.speed = None
        self.estops = 0

    def set_speed(self, v):
        self.speed = v
        return True

    def add_move_lin(self, *a):
        self.sent.append(("lin", *a))
        return len(self.sent)

    def add_move_ptp(self, *a):
        self.sent.append(("ptp", *a))
        return len(self.sent)

    def get_tcp_position(self):
        return dict(CUR_TCP)

    def read_variable(self, name):
        return "#T1"

    def emergency_stop(self):
        self.estops += 1


@pytest.fixture
def app(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    import main as M

    dialogs = []  # (종류, 제목, 본문) — 확인창 내용 검사용

    def record(kind, ret):
        def fn(parent, title, msg, *a, **k):
            dialogs.append((kind, title, msg))
            return ret

        return staticmethod(fn)

    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, record(name, QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question", record("question", QMessageBox.Yes))

    w = M.VisuPickApp()
    w.robot = FakeRobot()
    w.dialogs = dialogs
    yield w
    w.robot = None  # 남은 모드 폴링 타이머가 가짜 로봇을 부르지 않게


@pytest.fixture
def vtab(app):
    t = app.verification_tab
    t.z_min_spin.setValue(0)
    return t


def compute(t, monkeypatch, normal=NORMAL_UP, point=CORNER_BASE):
    """캡처가 끝난 상태를 만들고 '타겟 위치 계산'을 누른다 (카메라→base 변환은 고정값으로 대체)."""
    monkeypatch.setattr(type(t), "T_calib", property(lambda s: np.eye(4)))
    monkeypatch.setattr(t.main.calib, "cam_to_base", lambda p, n=None, tcp=None: (np.array(point), None if normal is None else np.array(normal)))
    t.corner_cam = np.array([1.0, 2.0, 300.0])
    t.normal_cam = np.array([0.0, 0.0, -1.0])
    t.current_tcp = dict(CUR_TCP)
    t._compute_target()


def tool_z(pose):
    return tcp_to_homogeneous(pose)[:3, 2]


def xyz(pose):
    return np.array([pose["x"], pose["y"], pose["z"]])


# ── 1) 공유 ────────────────────────────────────────────────────────────


def test_move_function_is_shared_by_all_robot_tabs():
    import main as M
    from robot_control_mixin import RobotControlMixin

    for cls in (M.BinPickingTab, M.CADMatchingTab, M.VerificationTab):
        assert cls._execute_move is RobotControlMixin._execute_move
        assert "_execute_move" not in cls.__dict__, f"{cls.__name__} 에 이동 함수 사본이 다시 생겼다"


# ── 2) 버튼 상태 ────────────────────────────────────────────────────────


class TestButtonState:
    def test_disabled_and_refuses_before_compute(self, app, vtab):
        assert not vtab.btn_move.isEnabled()
        assert vtab._move_target() is None
        vtab._execute_move()  # 버튼을 거치지 않는 호출도 막혀야 한다
        assert app.robot.sent == []
        assert app.dialogs[-1][2] == vtab.MOVE_NO_TARGET_MSG

    def test_compute_enables_and_offers_both_poses(self, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        assert vtab.btn_move.isEnabled()
        assert set(vtab._verify_poses) == {"keep", "normal"}
        keep = vtab._verify_poses["keep"]
        assert np.allclose(xyz(keep), CORNER_BASE)
        assert (keep["a"], keep["b"], keep["c"]) == (CUR_TCP["a"], CUR_TCP["b"], CUR_TCP["c"])

    def test_new_capture_clears_targets_even_if_capture_fails(self, app, vtab, monkeypatch):
        compute(vtab, monkeypatch)

        class Cam:
            connected = True
            is_capture_ready = True

            def capture(self):
                return None  # 캡처 실패

        monkeypatch.setattr(app, "camera", Cam())
        vtab._capture()
        assert not vtab.btn_move.isEnabled()
        assert vtab._verify_poses == {}
        assert vtab.target_labels["X"].text() == "---"


# ── 3) 표면 위 여유 ─────────────────────────────────────────────────────


class TestHover:
    def test_keep_rotation_backs_off_along_tool_z(self, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        vtab.hover_spin.setValue(10)
        p = vtab._move_target()
        # Tool +Z 가 아래를 향하므로 '물러나기' = 위로 10mm
        assert np.allclose(xyz(p), CORNER_BASE + [0, 0, 10])
        assert (p["a"], p["b"], p["c"]) == (CUR_TCP["a"], CUR_TCP["b"], CUR_TCP["c"])

    def test_normal_pose_backs_off_along_surface_normal(self, vtab, monkeypatch):
        n = np.array([0.0, 0.6, 0.8])  # 기울어진 체커보드
        compute(vtab, monkeypatch, normal=n)
        vtab.move_target_combo.setCurrentIndex(vtab.move_target_combo.findData("normal"))
        vtab.hover_spin.setValue(15)
        base = vtab._verify_poses["normal"]
        p = vtab._move_target()
        # 수직 접근 자세는 Tool +Z = -법선 → 물러나는 방향 = 법선 바깥쪽
        assert np.allclose(tool_z(base), -n, atol=1e-6)
        assert np.allclose(xyz(p) - xyz(base), n * 15, atol=1e-6)
        assert np.allclose([p["a"], p["b"], p["c"]], [base["a"], base["b"], base["c"]])

    def test_zero_hover_goes_to_surface(self, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        vtab.hover_spin.setValue(0)
        assert np.allclose(xyz(vtab._move_target()), CORNER_BASE)


# ── 4) 법선 없음 ────────────────────────────────────────────────────────


def test_normal_choice_disabled_when_normal_missing(vtab, monkeypatch):
    combo = vtab.move_target_combo
    combo.setCurrentIndex(combo.findData("normal"))
    compute(vtab, monkeypatch, normal=None)
    assert set(vtab._verify_poses) == {"keep"}
    assert not combo.model().item(combo.findData("normal")).isEnabled()
    assert combo.currentData() == "keep"  # 없는 자세를 고른 채로 남지 않는다
    # 다음 계산에서 법선이 나오면 다시 고를 수 있다
    compute(vtab, monkeypatch)
    assert combo.model().item(combo.findData("normal")).isEnabled()


# ── 5) 큐에 들어가는 모션 ───────────────────────────────────────────────


class TestQueuedMotion:
    def test_single_lin_to_hover_point(self, app, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        vtab.hover_spin.setValue(10)
        vtab.use_approach.setChecked(False)
        vtab.move_mode_combo.setCurrentIndex(0)  # LIN
        vtab.btn_move.click()
        assert len(app.robot.sent) == 1
        kind, *pose = app.robot.sent[0]
        assert kind == "lin"
        assert np.allclose(pose, [*(CORNER_BASE + [0, 0, 10]), CUR_TCP["a"], CUR_TCP["b"], CUR_TCP["c"]])
        assert app.robot.speed == vtab.speed_spin.value()
        msg = next(m for k, _, m in app.dialogs if k == "question")
        assert "대상: 체커보드 0번 코너" in msg and "표면 위 10mm" in msg

    def test_approach_target_retract(self, app, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        vtab.hover_spin.setValue(10)
        vtab.use_approach.setChecked(True)
        vtab.approach_dist.setValue(50)
        vtab.move_mode_combo.setCurrentIndex(1)  # PTP — 접근만 PTP, 목표·철수는 LIN 강제
        vtab._execute_move()
        kinds = [s[0] for s in app.robot.sent]
        assert kinds == ["ptp", "lin", "lin"]
        target = CORNER_BASE + [0, 0, 10]
        assert np.allclose(app.robot.sent[1][1:4], target)
        assert np.allclose(app.robot.sent[0][1:4], target + [0, 0, 50])
        assert app.robot.sent[0][1:] == app.robot.sent[2][1:]

    def test_z_limit_blocks_motion(self, app, vtab, monkeypatch):
        compute(vtab, monkeypatch)
        vtab.z_min_spin.setValue(100)  # 목표 Z(30) 가 한계보다 낮다
        vtab._execute_move()
        assert app.robot.sent == []
        assert any(k == "critical" and "Z 안전 한계" in t for k, t, _ in app.dialogs)


# ── 6) 다른 탭 / 공용 동작 ──────────────────────────────────────────────


class TestOtherTabsAndShared:
    def test_bin_picking_move_unchanged(self, app):
        t = app.bin_picking_tab
        t.z_min_spin.setValue(0)
        t.target_pose = {"x": 300.0, "y": 0.0, "z": 50.0, "a": 0.0, "b": 0.0, "c": 180.0}
        t._execute_move()  # 기본: 접근/철수 사용
        assert [s[0] for s in app.robot.sent] == ["lin", "lin", "lin"]
        msg = next(m for k, _, m in app.dialogs if k == "question")
        assert "대상:" not in msg  # 빈 픽킹은 대상 설명 줄이 없던 그대로

    def test_cad_dialog_names_instance(self, app):
        t = app.cad_matching_tab
        t.z_min_spin.setValue(0)
        t.selected_idx = 2
        t.target_pose = {"x": 300.0, "y": 0.0, "z": 50.0, "a": 0.0, "b": 0.0, "c": 180.0}
        t._execute_move()
        assert len(app.robot.sent) == 3
        msg = next(m for k, _, m in app.dialogs if k == "question")
        assert "CAD 매칭 인스턴스 #3" in msg

    def test_robot_connected_enables_home_without_sequence_queue(self, app, vtab):
        # 검증 탭에는 시퀀스 큐(btn_add_home_to_seq)가 없다 — 그래도 깨지지 않아야 한다
        assert not hasattr(vtab, "btn_add_home_to_seq")
        app.home_pose = dict(CUR_TCP)
        vtab._on_robot_connected()
        assert vtab.btn_set_home.isEnabled() and vtab.btn_move_home.isEnabled()
        assert "T1" in vtab.mode_label.text()  # 연결 즉시 모드 라벨 갱신

    def test_space_estop_reaches_verification_tab(self, app, vtab):
        app.tabs.setCurrentWidget(vtab)
        app._emergency_stop_current_tab()
        assert app.robot.estops == 1
