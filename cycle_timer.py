"""
Cycle Timer
===========
연속 픽 한 사이클에 걸린 시간을 **단계별로** 재는 모듈. Qt/로봇 의존이 없는 순수 모듈이라
가짜 시계(clock)를 넣어 테스트한다 (tests/test_cycle_timer.py).

용어
  - 사이클 시간(cycle time): 물체 하나를 처리하는 데 걸린 시간. 여기서는
    "캡처 시작 → 놓고 Home 에 도착"까지. 빈 피킹 성능을 말할 때 가장 먼저 묻는 숫자다.
  - 시간당 픽 수(PPH, picks per hour): 한 시간에 몇 개를 집을 수 있나. 사이클 사이의
    대기 시간까지 포함해야 실제 처리량이므로 "평균 사이클 시간의 역수"가 아니라
    **실제로 흐른 시간**으로 계산한다 (stats() 참고).

왜 단계별로 나누나
  총 시간만 알면 "느리다"는 것만 알 뿐 **어디를 줄여야 하는지** 모른다. 비전(캡처·검출)이
  문제인지 로봇 이동이 문제인지에 따라 대책이 완전히 다르다 — 비전이면 모델/해상도,
  로봇이면 속도·경로·Approach 거리. 그래서 사이클을 네 단계로 쪼개 잰다:

    capture(캡처) → detect(검출) → plan(판단: 여는 방향·객체 선택·파지 자세) → robot(로봇 동작)

  각 단계 시간 = 바로 앞 경계(mark)부터 이번 경계까지의 경과 시간이다. 경계를 찍는 위치는
  호출 측(bin_picking_tab._auto_step / _auto_after_pick)이 정한다.

측정에서 빼는 것
  - **비상정지로 멈춰 있던 시간**: 사람이 해제 버튼을 누르기까지의 시간은 장비 성능이 아니다.
    mark(..., exclude_s=) 로 그 단계에서 뺀다 (멈춘 시간은 RobotControlMixin 이 잰다).
  - **SAM3 모델 첫 로드**: 수십 초가 걸려 평균을 크게 왜곡한다. 해당 사이클을 warmup 으로
    표시해 기록은 남기되 통계에서는 뺀다.

CSV 기록 (CycleCsvLog)
  화면 표시는 앱을 끄면 사라지므로, 연속 픽 1회 실행마다 CSV 파일 1개에 사이클별 시간을
  남긴다. 사이클이 끝날 때마다 **바로 한 줄씩** 써서, 도중에 앱이 죽거나 비상정지로 끝나도
  그때까지의 기록은 남는다.
"""

import csv
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

# (키, 화면 표시 이름) — 순서가 곧 사이클 안에서의 진행 순서
PHASES = (
    ("capture", "캡처"),
    ("detect", "검출"),
    ("plan", "판단"),
    ("robot", "로봇"),
)
PHASE_LABELS = dict(PHASES)


@dataclass
class CycleRecord:
    """완료된 사이클 1개의 측정 결과 (시간 단위: 초)."""

    index: int  # 이번 실행에서 몇 번째로 완료된 사이클인가 (1부터)
    phases: Dict[str, float] = field(default_factory=dict)  # 단계 키 → 소요 시간
    t_start: float = 0.0  # 시계 값 — PPH 계산용 (사이클 사이 대기를 포함하려고)
    t_end: float = 0.0
    paused_s: float = 0.0  # 측정에서 뺀 정지 시간 (참고용으로 기록)
    warmup: bool = False  # 모델 첫 로드 포함 → 통계 제외

    @property
    def total(self) -> float:
        return sum(self.phases.values())


class CycleTimer:
    """사이클 단위로 단계 시간을 잰다.

    사용 순서:  reset() → [start_cycle() → mark("capture") → ... → mark("robot") → finish_cycle()] × N
    중간에 사이클이 끝까지 못 가면 finish_cycle() 을 부르지 않으면 된다 — 다음 start_cycle() 이나
    reset() 이 미완료 사이클을 버린다 (집지 못한 사이클은 사이클 시간이 아니다).
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        # monotonic: 시스템 시계 변경(NTP 보정 등)에 영향받지 않는 경과 시간 전용 시계
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        self.records: List[CycleRecord] = []
        self._cur: Optional[CycleRecord] = None
        self._t_last = 0.0

    @property
    def in_cycle(self) -> bool:
        return self._cur is not None

    def start_cycle(self) -> None:
        now = self._clock()
        self._cur = CycleRecord(index=len(self.records) + 1, t_start=now)
        self._t_last = now

    def mark(self, phase: str, exclude_s: float = 0.0) -> None:
        """직전 경계부터 지금까지를 phase 의 시간으로 기록. exclude_s 만큼은 빼고 센다."""
        if self._cur is None:
            return
        now = self._clock()
        exclude_s = max(0.0, float(exclude_s))
        dt = max(0.0, now - self._t_last - exclude_s)
        self._cur.phases[phase] = self._cur.phases.get(phase, 0.0) + dt
        self._cur.paused_s += exclude_s
        self._t_last = now

    def flag_warmup(self) -> None:
        """이번 사이클은 모델 첫 로드를 포함한다 → 통계에서 뺀다."""
        if self._cur is not None:
            self._cur.warmup = True

    def finish_cycle(self) -> Optional[CycleRecord]:
        if self._cur is None:
            return None
        rec = self._cur
        rec.t_end = self._clock()
        self.records.append(rec)
        self._cur = None
        return rec

    def stats(self) -> Optional[Dict]:
        """완료된 사이클 통계. 완료된 사이클이 없으면 None.

        warmup 사이클은 기본적으로 빼고 계산한다. 단, 전부 warmup 이면(1회만 돈 경우 등)
        뺄 수가 없으므로 그대로 쓰고 `warmup_only=True` 로 알린다.

        PPH(시간당 픽 수) = 사이클 수 ÷ 실제 경과 시간 × 3600.
          실제 경과 시간 = 통계 대상 첫 사이클 시작 ~ 마지막 사이클 끝 − 정지 시간.
          사이클 사이의 대기(다음 사이클 예약 지연 등)도 처리량을 깎으므로 포함한다.
          1/평균사이클 로 계산하면 이 대기가 빠져 처리량을 부풀린다.
        """
        if not self.records:
            return None
        steady = [r for r in self.records if not r.warmup]
        basis = steady or self.records
        totals = [r.total for r in basis]
        phase_mean = {k: sum(r.phases.get(k, 0.0) for r in basis) / len(basis) for k, _ in PHASES}

        span = basis[-1].t_end - basis[0].t_start - sum(r.paused_s for r in basis)
        pph = len(basis) / span * 3600.0 if span > 0 else None

        return {
            "count": len(self.records),  # 완료된 사이클 전체
            "n": len(basis),  # 통계에 쓴 사이클 수
            "n_warmup_excluded": len(self.records) - len(steady) if steady else 0,
            "warmup_only": not steady,
            "last": self.records[-1],
            "mean": sum(totals) / len(totals),
            "min": min(totals),
            "max": max(totals),
            "phase_mean": phase_mean,
            "pph": pph,
        }


def format_phases(phases: Dict[str, float], sep: str = " + ") -> str:
    """{'capture': 0.42, ...} → '캡처 0.42 + 검출 0.61 + ...' (기록된 단계만, 진행 순서대로)."""
    return sep.join(f"{label} {phases[key]:.2f}" for key, label in PHASES if key in phases)


def format_cycle_report(timer: CycleTimer) -> str:
    """탭의 '사이클 시간' 라벨에 표시할 여러 줄 문자열."""
    st = timer.stats()
    if st is None:
        return "사이클 시간: 완료된 사이클 없음"
    last: CycleRecord = st["last"]
    tags = []
    if last.warmup:
        tags.append("모델 로드 포함")
    if last.paused_s > 0:
        tags.append(f"정지 {last.paused_s:.1f}s 제외")
    tag = f" ({', '.join(tags)})" if tags else ""

    lines = [
        f"마지막 {last.index}회차: {last.total:.2f}s{tag}",
        f"  = {format_phases(last.phases)}",
    ]
    head = f"평균 {st['mean']:.2f}s · 최소 {st['min']:.2f}s · 최대 {st['max']:.2f}s"
    if st["pph"] is not None:
        head += f" · 시간당 약 {st['pph']:.0f}개"
    lines.append(head)
    lines.append(f"  평균 구성: {format_phases(st['phase_mean'], sep=' · ')}")
    if st["n_warmup_excluded"]:
        lines.append(f"  (모델 로드가 포함된 {st['n_warmup_excluded']}회는 통계에서 제외, {st['n']}회 기준)")
    elif st["warmup_only"]:
        lines.append("  (모델 로드가 포함된 사이클뿐이라 실제보다 느리게 나옴)")
    return "\n".join(lines)


# ── CSV 기록 ────────────────────────────────────────────────────────────

# 한 줄 = 완료된 사이클 1개. 뒤쪽 '실행 조건' 열은 같은 실행 안에서는 모든 줄이 같은 값이다.
# 조건을 줄마다 반복하는 이유: 여러 실행의 CSV 를 합쳐 비교할 때(속도 30% vs 50% 등)
# 파일 이름이나 별도 메모 없이 줄만 보고 조건을 알 수 있어야 하기 때문이다.
CSV_COLUMNS = (
    "회차",
    "완료 시각",
    "사이클(s)",
    *(f"{label}(s)" for _, label in PHASES),
    "정지 제외(s)",
    "모델 로드 포함",
    # 실행 조건 (연속 픽 시작 시점의 설정)
    "운전 모드",
    "속도(%)",
    "선택 기준",
    "검출 텍스트",
    "흡착 대기(s)",
    "Approach(mm)",
)
CONTEXT_COLUMNS = CSV_COLUMNS[CSV_COLUMNS.index("운전 모드") :]


class CycleCsvLog:
    """연속 픽 1회 실행 = CSV 파일 1개. 사이클이 끝날 때마다 append() 로 한 줄씩 바로 쓴다.

    - 파일은 **첫 append 때** 만든다. 한 사이클도 완료하지 못한 실행(바로 정지·빈 상자)은
      빈 파일을 남기지 않는다.
    - 매번 열고 닫는다. 사이클이 수 초 간격이라 비용은 무시할 수준이고, 그 대신 앱이 도중에
      죽어도 이미 쓴 줄은 디스크에 남는다.
    - 인코딩은 utf-8-sig(맨 앞에 BOM). Windows Excel 은 BOM 이 없는 UTF-8 CSV 의 한글을
      깨뜨려 보여 주기 때문이다. pandas.read_csv 도 이 인코딩을 그대로 읽는다.
      (추가 모드로 열면 파이썬이 파일 중간에는 BOM 을 다시 쓰지 않는다 — 테스트로 확인)
    """

    def __init__(self, path, context: Optional[Dict[str, object]] = None, now: Callable[[], datetime] = datetime.now):
        self.path = Path(path)
        unknown = set(context or {}) - set(CONTEXT_COLUMNS)
        if unknown:  # 오타로 열이 조용히 비는 것을 막는다
            raise ValueError(f"알 수 없는 실행 조건 열: {sorted(unknown)}")
        self.context = dict(context or {})
        self._now = now
        self.rows = 0

    def append(self, rec: CycleRecord) -> None:
        row = {
            "회차": rec.index,
            "완료 시각": self._now().isoformat(timespec="seconds"),
            "사이클(s)": f"{rec.total:.3f}",
            "정지 제외(s)": f"{rec.paused_s:.3f}",
            "모델 로드 포함": "예" if rec.warmup else "아니오",
        }
        for key, label in PHASES:
            row[f"{label}(s)"] = f"{rec.phases[key]:.3f}" if key in rec.phases else ""
        row.update(self.context)

        new_file = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        self.rows += 1
