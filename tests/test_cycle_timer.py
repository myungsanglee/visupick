"""연속 픽 사이클 시간 측정 (cycle_timer.py + 빈 픽킹 탭 연결).

배경: 데모에서 "사이클 약 10초"라고 말했지만 실제로 잰 값이 아니었다. 이제 앱이
캡처 → 검출 → 판단 → 로봇 단계별로 재서 보여 준다. 이 파일은
  1) 단계 시간·통계·시간당 개수 계산이 맞는지 (가짜 시계로 결정적으로 검증),
  2) 탭이 경계를 올바른 위치에서 찍고, 비상정지 시간을 빼고, 미완료 사이클을 버리는지
를 확인한다.
"""

import numpy as np
import pytest

from cycle_timer import CSV_COLUMNS, CycleCsvLog, CycleTimer, format_cycle_report, format_phases


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def run_cycle(timer, clock, cap=0.5, det=0.7, plan=0.1, robot=8.0, paused=0.0, gap=0.0, warmup=False):
    """사이클 1개를 가짜 시계로 돌린다. gap 은 다음 사이클 전 대기(예약 지연)."""
    timer.start_cycle()
    clock.advance(cap)
    timer.mark("capture")
    if warmup:
        timer.flag_warmup()
    clock.advance(det)
    timer.mark("detect")
    clock.advance(plan)
    timer.mark("plan")
    clock.advance(robot + paused)  # 실제로 흐른 시간에는 정지 시간도 들어 있다
    timer.mark("robot", exclude_s=paused)
    rec = timer.finish_cycle()
    clock.advance(gap)
    return rec


@pytest.fixture
def clk():
    return FakeClock()


@pytest.fixture
def timer(clk):
    return CycleTimer(clock=clk)


class TestPhases:
    def test_phase_durations_and_total(self, timer, clk):
        rec = run_cycle(timer, clk)
        assert rec.phases == pytest.approx({"capture": 0.5, "detect": 0.7, "plan": 0.1, "robot": 8.0})
        assert rec.total == pytest.approx(9.3)
        assert rec.index == 1

    def test_pause_excluded_from_robot_phase(self, timer, clk):
        """비상정지 후 해제까지 30초 기다려도 사이클 시간은 그대로여야 한다."""
        rec = run_cycle(timer, clk, paused=30.0)
        assert rec.phases["robot"] == pytest.approx(8.0)
        assert rec.total == pytest.approx(9.3)
        assert rec.paused_s == pytest.approx(30.0)

    def test_unfinished_cycle_not_recorded(self, timer, clk):
        """캡처·검출만 하고 멈춘 사이클(빈 비움 확인 등)은 기록하지 않는다."""
        run_cycle(timer, clk)
        timer.start_cycle()
        clk.advance(0.5)
        timer.mark("capture")
        timer.start_cycle()  # 다음 실행에서 새로 시작 → 이전 미완료는 버려진다
        assert len(timer.records) == 1

    def test_mark_without_cycle_is_noop(self, timer):
        timer.mark("capture")
        assert timer.finish_cycle() is None
        assert timer.stats() is None

    def test_reset_clears(self, timer, clk):
        run_cycle(timer, clk)
        timer.reset()
        assert timer.records == [] and timer.stats() is None


class TestStats:
    def test_mean_min_max(self, timer, clk):
        for robot in (8.0, 9.0, 10.0):
            run_cycle(timer, clk, robot=robot)
        st = timer.stats()
        assert st["count"] == 3 and st["n"] == 3
        assert st["mean"] == pytest.approx(10.3)
        assert st["min"] == pytest.approx(9.3)
        assert st["max"] == pytest.approx(11.3)
        assert st["phase_mean"]["robot"] == pytest.approx(9.0)

    def test_warmup_excluded(self, timer, clk):
        """SAM3 첫 로드(30초)가 낀 1회차가 평균을 망치지 않아야 한다."""
        run_cycle(timer, clk, det=30.0, warmup=True)
        run_cycle(timer, clk)
        run_cycle(timer, clk)
        st = timer.stats()
        assert st["count"] == 3
        assert st["n"] == 2 and st["n_warmup_excluded"] == 1
        assert st["mean"] == pytest.approx(9.3)
        assert st["max"] == pytest.approx(9.3)

    def test_warmup_only_still_reports(self, timer, clk):
        run_cycle(timer, clk, det=30.0, warmup=True)
        st = timer.stats()
        assert st["warmup_only"] and st["n"] == 1
        assert st["mean"] == pytest.approx(38.6)

    def test_pph_includes_gap_between_cycles(self, timer, clk):
        """시간당 개수는 사이클 사이 대기까지 포함한 실제 경과 시간 기준."""
        for _ in range(3):
            run_cycle(timer, clk, robot=8.0, gap=0.4)  # 사이클 9.3s + 대기 0.4s
        st = timer.stats()
        # 경과 = 첫 시작 ~ 마지막 끝 = 9.3×3 + 0.4×2 = 28.7s → 3/28.7×3600
        assert st["pph"] == pytest.approx(3 / 28.7 * 3600)
        assert st["pph"] < 3600 / st["mean"]  # 1/평균 으로 계산하면 부풀려진다

    def test_pph_excludes_pause(self, timer, clk):
        run_cycle(timer, clk, paused=60.0)
        st = timer.stats()
        assert st["pph"] == pytest.approx(3600 / 9.3)


class TestFormat:
    def test_phases_in_order(self):
        s = format_phases({"robot": 8.0, "capture": 0.5, "detect": 0.7, "plan": 0.1})
        assert s == "캡처 0.50 + 검출 0.70 + 판단 0.10 + 로봇 8.00"

    def test_report(self, timer, clk):
        run_cycle(timer, clk, det=30.0, warmup=True)
        run_cycle(timer, clk, paused=5.0)
        text = format_cycle_report(timer)
        assert "마지막 2회차: 9.30s (정지 5.0s 제외)" in text
        assert "= 캡처 0.50 + 검출 0.70 + 판단 0.10 + 로봇 8.00" in text
        assert "평균 9.30s" in text and "시간당 약" in text
        assert "모델 로드가 포함된 1회는 통계에서 제외" in text

    def test_report_empty(self, timer):
        assert "완료된 사이클 없음" in format_cycle_report(timer)


# ── 탭 연결 ─────────────────────────────────────────────────────────────
# 하드웨어·SAM3 없이 _auto_step / _auto_after_pick 이 경계를 제자리에서 찍는지 본다.
# 캡처·검출 등 각 단계는 가짜 시계를 정해진 만큼 앞으로 돌리는 스텁으로 바꾼다.


@pytest.fixture
def auto_tab(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    import main as M

    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))

    w = M.VisuPickApp()
    t = w.bin_picking_tab
    clk = FakeClock()
    t._auto_timing = CycleTimer(clock=clk)
    t._runs = []  # _run_cycle 호출 기록 (on_done 을 테스트가 직접 부른다)

    pose = {"x": 0.0, "y": 0.0, "z": 300.0, "a": 0.0, "b": 180.0, "c": 0.0}
    w.home_pose = dict(pose)
    w.place_pose = dict(pose)
    w.home_axis = w.place_axis = None
    t.z_min_spin.setValue(0)

    class Sam3:
        loaded = True

    t._sam3 = Sam3()

    def capture():
        clk.advance(0.5)
        t.current_image = np.zeros((10, 10, 3), np.uint8)

    def detect():
        clk.advance(0.7)
        t.pick_objects = [{"index": 0}]

    def select(i):
        t.target_pose = dict(pose)

    monkeypatch.setattr(t, "_capture", capture)
    monkeypatch.setattr(t, "_detect_sam3", detect)
    monkeypatch.setattr(t, "_detect_opening", lambda: clk.advance(0.1))
    monkeypatch.setattr(t, "_auto_pick_index", lambda: 0)
    monkeypatch.setattr(t, "_select_object", select)
    monkeypatch.setattr(t, "_run_cycle", lambda steps, msg, on_done=None, on_abort=None: t._runs.append(on_done))

    t._auto_running = True
    t._auto_done = 0
    t.auto_max_spin.setValue(5)
    yield t, clk
    t._auto_running = False  # 예약된 다음 _auto_step 이 나중에 돌아도 바로 빠져나가게


def robot_phase(t, clk, secs, paused=0.0):
    """로봇 단계 흉내: secs(+정지 시간) 흐른 뒤 사이클 완료 콜백."""
    clk.advance(secs + paused)
    t._cycle_paused_secs = paused  # _run_cycle/_cycle_resume 이 채우는 값
    t._runs.pop()()


class TestTabWiring:
    def test_one_cycle_recorded_with_phases(self, auto_tab):
        t, clk = auto_tab
        t._auto_step()
        assert len(t._runs) == 1, "픽 사이클이 시작되지 않음"
        robot_phase(t, clk, 8.0)
        rec = t._auto_timing.records[-1]
        assert rec.phases == pytest.approx({"capture": 0.5, "detect": 0.7, "plan": 0.1, "robot": 8.0})
        assert "마지막 1회차: 9.30s" in t.auto_cycle_label.text()

    def test_estop_pause_excluded(self, auto_tab):
        t, clk = auto_tab
        t._auto_step()
        robot_phase(t, clk, 8.0, paused=42.0)
        rec = t._auto_timing.records[-1]
        assert rec.total == pytest.approx(9.3)
        assert "정지 42.0s 제외" in t.auto_cycle_label.text()

    def test_first_model_load_flagged(self, auto_tab):
        t, clk = auto_tab
        t._sam3.loaded = False
        t._auto_step()
        robot_phase(t, clk, 8.0)
        assert t._auto_timing.records[-1].warmup

    def test_empty_bin_check_not_recorded(self, auto_tab, monkeypatch):
        """마지막의 '검출 0개 → 빈 비움 완료' 확인 사이클은 사이클 시간에 들어가면 안 된다."""
        t, clk = auto_tab
        t._auto_step()
        robot_phase(t, clk, 8.0)
        monkeypatch.setattr(t, "_detect_sam3", lambda: setattr(t, "pick_objects", []))
        t._auto_step()
        assert not t._auto_running
        assert len(t._auto_timing.records) == 1
        assert "평균 9.30s" in t.main.statusBar().currentMessage()

    def test_stop_button_mid_cycle_still_records(self, auto_tab):
        """정지 버튼은 '현재 사이클을 마치는 대로' 멈춘다 → 그 사이클은 끝까지 갔으니 기록."""
        t, clk = auto_tab
        t._auto_step()
        t._auto_stop("사용자 정지")
        robot_phase(t, clk, 8.0)
        assert len(t._auto_timing.records) == 1


class TestCsvLog:
    """사이클 시간 CSV — 앱을 꺼도 실측 수치가 남아야 한다."""

    CTX = {"운전 모드": "AUT", "속도(%)": 30, "선택 기준": "가장 위 (Z 최대)", "검출 텍스트": "case", "흡착 대기(s)": 0.5, "Approach(mm)": 100}

    @staticmethod
    def read(path):
        import csv

        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_no_file_until_first_cycle(self, tmp_path):
        """한 사이클도 못 끝낸 실행은 빈 파일을 남기지 않는다."""
        log = CycleCsvLog(tmp_path / "logs" / "a.csv", self.CTX)
        assert not log.path.exists() and log.rows == 0

    def test_rows_and_context(self, timer, clk, tmp_path):
        from datetime import datetime

        log = CycleCsvLog(tmp_path / "logs" / "a.csv", self.CTX, now=lambda: datetime(2026, 11, 30, 10, 0, 5))
        log.append(run_cycle(timer, clk, det=30.0, warmup=True))
        log.append(run_cycle(timer, clk, paused=12.0))
        rows = self.read(log.path)
        assert list(rows[0].keys()) == list(CSV_COLUMNS)
        assert len(rows) == 2 and log.rows == 2
        r = rows[1]
        assert r["회차"] == "2" and r["완료 시각"] == "2026-11-30T10:00:05"
        assert r["사이클(s)"] == "9.300" and r["로봇(s)"] == "8.000" and r["캡처(s)"] == "0.500"
        assert r["정지 제외(s)"] == "12.000" and r["모델 로드 포함"] == "아니오"
        assert rows[0]["모델 로드 포함"] == "예"
        # 실행 조건은 모든 줄에 반복 — 여러 실행의 CSV 를 합쳐도 줄만 보고 조건을 안다
        for row in rows:
            assert row["운전 모드"] == "AUT" and row["속도(%)"] == "30" and row["검출 텍스트"] == "case"

    def test_bom_written_once(self, timer, clk, tmp_path):
        """Excel 한글용 BOM 은 파일 맨 앞 한 번만 — 추가 모드에서 줄마다 끼면 값이 깨진다."""
        log = CycleCsvLog(tmp_path / "a.csv", self.CTX)
        for _ in range(3):
            log.append(run_cycle(timer, clk))
        raw = log.path.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        assert raw.count(b"\xef\xbb\xbf") == 1

    def test_missing_phase_left_blank(self, timer, clk, tmp_path):
        timer.start_cycle()
        clk.advance(1.0)
        timer.mark("robot")
        log = CycleCsvLog(tmp_path / "a.csv")
        log.append(timer.finish_cycle())
        r = self.read(log.path)[0]
        assert r["로봇(s)"] == "1.000" and r["캡처(s)"] == "" and r["운전 모드"] == ""

    def test_unknown_context_key_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            CycleCsvLog(tmp_path / "a.csv", {"속도": 30})  # '속도(%)' 오타


class TestTabCsv:
    def test_start_creates_log_with_run_conditions(self, auto_tab, tmp_path, monkeypatch):
        """_auto_start 가 시작 시점의 모드·속도 등을 담은 CSV 를 준비하고, 사이클마다 한 줄씩 쓴다."""
        from PySide6.QtWidgets import QMessageBox

        t, clk = auto_tab
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
        monkeypatch.setattr(type(t), "T_calib", property(lambda s: np.eye(4)))
        monkeypatch.setattr(t, "_cycle_log_dir", str(tmp_path / "cycle_logs"))
        monkeypatch.setattr(t, "_current_mode", "T1", raising=False)

        class Robot:
            def set_speed(self, v):
                pass

        class Cam:
            is_capture_ready = True

        monkeypatch.setattr(t.main, "robot", Robot())
        monkeypatch.setattr(t.main, "camera", Cam())
        monkeypatch.setattr(t, "_check_motion_allowed", lambda: True)
        t.sam3_prompt_input.setText("case")
        t.speed_spin.setValue(30)
        t._auto_running = False
        t._auto_start()
        assert t._auto_running, "연속 픽이 시작되지 않음"

        # _auto_start 는 첫 사이클을 QTimer.singleShot(0) 으로 예약한다. 실제 앱처럼 이벤트 처리로
        # 실행시킨다 (_auto_step 을 직접 또 부르면 그 안의 processEvents 가 예약분까지 돌려 사이클이 겹친다)
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        assert len(t._runs) == 1, "첫 사이클이 실행되지 않음"
        robot_phase(t, clk, 8.0)
        rows = TestCsvLog.read(t._auto_csv.path)
        assert len(rows) == 1
        assert rows[0]["사이클(s)"] == "9.300"
        assert rows[0]["운전 모드"] == "T1" and rows[0]["속도(%)"] == "30" and rows[0]["검출 텍스트"] == "case"
        assert "CSV: " in t.auto_cycle_label.text() and "cycle_" in t.auto_cycle_label.text()

        t._auto_stop("사용자 정지")
        assert "기록:" in t.main.statusBar().currentMessage()

    def test_write_failure_does_not_stop_picking(self, auto_tab, tmp_path):
        """디스크 문제로 기록이 실패해도 자율 동작 중인 연속 픽은 계속돼야 한다."""
        t, clk = auto_tab
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x")  # 같은 이름의 '파일'이 있어 폴더를 만들 수 없다 → OSError
        t._auto_csv = CycleCsvLog(blocker / "a.csv")
        t._auto_step()
        robot_phase(t, clk, 8.0)
        assert t._auto_running
        assert t._auto_csv_failed
        assert "기록 실패" in t.auto_cycle_label.text()
        assert len(t._auto_timing.records) == 1  # 화면 측정은 그대로


class TestMixinPauseAccounting:
    """_cycle_pause → _cycle_resume 사이 시간이 _cycle_paused_secs 에 쌓이는지 (실제 믹스인 코드)."""

    def test_pause_resume_accumulates(self, auto_tab, monkeypatch):
        import robot_control_mixin as rcm

        t, _ = auto_tab
        mono = FakeClock()
        monkeypatch.setattr(rcm.time, "monotonic", mono)

        class Robot:
            def read_variable(self, n):
                return "0"

            def clear_queue(self):
                return True

        t.main.robot = Robot()
        try:
            # fixture 가 인스턴스의 _run_cycle 을 스텁으로 바꿔 놨으므로 클래스의 원래 메서드를 직접 부른다
            rcm.RobotControlMixin._run_cycle(t, [("status", "x")], "테스트")
            t._cycle_timer.stop()  # 상태머신 틱은 이 테스트 대상이 아니다
            assert t._cycle_paused_secs == 0.0
            t._cycle_pause("비상정지")
            mono.advance(12.0)
            t._cycle_resume()
            t._cycle_timer.stop()
            t._cycle_pause("비상정지")
            mono.advance(3.0)
            t._cycle_resume()
            t._cycle_timer.stop()
            assert t._cycle_paused_secs == pytest.approx(15.0)
        finally:
            t._cycle_active = False
            t.main.robot = None
