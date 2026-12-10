#!/usr/bin/env python3
"""
Hand-eye 캘리브레이션 CLI — 새 방식(v2)과 기존 방식(legacy) 실행·비교.

예)
  # 새 방식, 세 소스 비교 (pnp / depth / hybrid) + LOO + bootstrap 300
  python tools/handeye_calib.py --session data/session_20260521_110209

  # 기존 방식과 나란히 비교 (legacy 도 포즈를 하나씩 빼서 다시 풀고 같은 지표로 평가)
  python tools/handeye_calib.py --session data/session_20260521_110209 --method both

  # OpenCV calibrateHandEye 단독(정밀화 없음)과 같은 LOO 로 비교 — "v2 로 얼마나 좋아졌나"
  python tools/handeye_calib.py --session data/session_20260521_110209 --opencv-baseline

  # 결과를 보고 쓸 소스를 정했으면 calibration_result.json 에 저장 (기존 파일은 .legacy.json 백업)
  python tools/handeye_calib.py --session data/... --final-source depth

출력: <세션>/handeye_v2/ 아래 result.json, loo_per_pose.csv, cross_eval.csv, report.md,
      (--learning-curve) learning_curve.csv/png, (--method both) legacy_comparison.csv,
      (--opencv-baseline) opencv_baseline.csv
--final-source 를 주지 않으면 calibration_result.json 은 건드리지 않는다.
--final-source 를 줘도 그 소스가 multi-start 미수렴이거나, LOO 가 상식선(--max-loo-mm / --max-loo-px)을 넘거나,
LOO 를 안 돌렸으면(--no-loo) 저장을 거부하고 종료 코드 1 을 낸다 (--force 로만 강제 저장).
--mode 를 생략했는데 세션에 mode 를 담은 calibration_result.json 이 없으면 eye_to_hand 로 계산하며 경고한다.
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

# 작은 행렬 연산 반복이라 BLAS 멀티스레드는 오히려 느리고 CPU 를 낭비한다 (handeye_v2._single_thread 참고).
# numpy 를 import 하기 전에 정해야 적용된다.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import calibration as calib  # noqa: E402
import handeye_v2 as hv  # noqa: E402

LEGACY_POSE_METHOD = {"pnp": "pnp", "depth": "pointcloud"}


def _progress(msg: str):
    # LOO / bootstrap / learning curve 는 줄을 덮어쓰고, 나머지는 새 줄
    if msg.startswith(("LOO", "bootstrap", "learning curve", "legacy LOO")):
        sys.stderr.write("\r" + msg[:100].ljust(100))
    else:
        sys.stderr.write("\r" + " " * 100 + "\r" + msg + "\n")
    sys.stderr.flush()


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Hand-eye 캘리브레이션 v2 / legacy 실행·비교")
    ap.add_argument("--session", required=True, help="세션 폴더 (pose_NNN/ 와 intrinsics.json 포함)")
    ap.add_argument("--method", choices=["new", "legacy", "both"], default="new")
    ap.add_argument("--source", choices=["compare", "pnp", "depth", "hybrid"], default="compare", help="compare = 세 소스 전부")
    ap.add_argument(
        "--mode",
        choices=["auto", "eye_to_hand", "eye_in_hand"],
        default="auto",
        help="auto = 기존 calibration_result.json 의 mode, 없으면 eye_to_hand (경고 출력 — 새 세션이면 직접 지정 권장)",
    )
    ap.add_argument("--board", default="8x6", help="내부 코너 수 가로x세로 (기본 8x6)")
    ap.add_argument("--square", type=float, default=25.0, help="칸 크기 mm (기본 25)")
    ap.add_argument("--depth-plane", action="store_true", help="depth 코너를 보드 평면(RANSAC)에 투영")
    ap.add_argument("--plane-thresh", type=float, default=1.0, help="RANSAC 평면 인라이어 거리 mm")
    ap.add_argument("--pnp-rms-factor", type=float, default=3.0)
    ap.add_argument("--max-nan-ratio", type=float, default=0.2)
    ap.add_argument("--f-scale-px", type=float, default=1.0)
    ap.add_argument("--f-scale-mm", type=float, default=0.5)
    ap.add_argument("--f-scale-hybrid", type=float, default=1.345)
    ap.add_argument("--sigma-px", type=float, default=None, help="hybrid 2D σ (기본: pnp 잔차 RMS 로 추정)")
    ap.add_argument("--sigma-mm", type=float, default=None, help="hybrid 3D σ (기본: depth 잔차 RMS 로 추정)")
    ap.add_argument("--test-poses", default="", help="테스트셋 포즈 번호 쉼표 구분 (예: 3,7,12)")
    ap.add_argument("--no-loo", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument(
        "--opencv-baseline",
        action="store_true",
        help="OpenCV calibrateHandEye 단독(정밀화 없음)을 같은 LOO 로 평가해 v2 와 비교 (opencv_baseline.csv, report.md)",
    )
    ap.add_argument("--lc-reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-source", choices=["pnp", "depth", "hybrid"], default=None, help="calibration_result.json 에 저장할 소스")
    ap.add_argument(
        "--max-loo-mm",
        type=float,
        default=hv.HandEyeConfig.sane_loo_mm,
        help="LOO 3D RMS 상식선 mm — 넘으면 판정에 입력 확인 안내, --final-source 저장 거부",
    )
    ap.add_argument("--max-loo-px", type=float, default=hv.HandEyeConfig.sane_loo_px, help="LOO 2D RMS 상식선 px (위와 같음)")
    ap.add_argument("--force", action="store_true", help="미수렴·상식선 초과·LOO 미실행이어도 --final-source 저장 (권장하지 않음)")
    ap.add_argument("--out", default=None, help="출력 폴더 (기본 <세션>/handeye_v2)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def _resolve_mode(session: Path, mode: str) -> tuple:
    """(모드, 출처). 출처: 'arg'(--mode 로 지정) / 'file'(기존 calibration_result.json) / 'default'(근거 없이 기본값).

    'default' 는 위험하다 — GUI 는 legacy 캘리브레이션을 돌려야 mode 를 파일에 남기므로, 데이터만 모은 새 세션은
    실제 설치와 무관하게 eye_to_hand 로 계산된다. 그래서 호출 쪽이 경고를 띄운다."""
    if mode != "auto":
        return mode, "arg"
    f = session / "calibration_result.json"
    if f.exists():
        try:
            m = json.loads(f.read_text()).get("mode")
            if m in ("eye_to_hand", "eye_in_hand"):
                return m, "file"
        except Exception:
            pass
    return "eye_to_hand", "default"


MODE_DEFAULT_WARNING = (
    "⚠ 모드를 정할 근거가 없어(세션에 mode 가 담긴 calibration_result.json 없음) 기본값 eye_to_hand 로 계산합니다. "
    "카메라가 로봇에 달려 있다면 --mode eye_in_hand 로 다시 실행하세요."
)


def run_legacy(session: Path, cfg: hv.HandEyeConfig, data: hv.SessionData, sources, loo: bool) -> dict:
    """기존 방식을 같은 평가 데이터(v2 의 u, q)로 평가한다.

    legacy 는 Y 를 풀지 않으므로, 평가에 필요한 Y 는 legacy 가 최종 채택한 포즈들로
    chordal mean(M_i⁻¹·X·B_i) 을 낸다 (v2 의 4단계 Y 초기값과 같은 식).
    """
    K, dist, objp = data.K, data.dist, data.objp
    train = [p for p in data.poses if p.number not in set(cfg.test_poses)]
    out = {}
    for s in sources:
        if s not in LEGACY_POSE_METHOD:
            continue
        pm = LEGACY_POSE_METHOD[s]
        obs = calib.load_legacy_observations(str(session), cfg.board_size, cfg.square_size, pm)
        idx = {n: i for i, n in enumerate(obs["names"])}

        def solve(exclude=None):
            keep = [i for i, n in enumerate(obs["names"]) if n != exclude]
            rep = calib.solve_hand_eye_legacy(
                [obs["T_gripper2base"][i] for i in keep],
                [obs["R_target2cam"][i] for i in keep],
                [obs["t_target2cam"][i] for i in keep],
                [obs["names"][i] for i in keep],
                cfg.mode,
            )
            X = rep["T"]
            Ys = []
            for n in rep["used_poses"]:
                i = idx[n]
                B = hv.make_T(obs["R_target2cam"][i], obs["t_target2cam"][i])
                Ys.append(hv.inv_T(hv.model_M(obs["T_gripper2base"][i], cfg.mode)) @ X @ B)
            return rep, X, hv.mean_transform(Ys)

        rep, X, Y = solve()
        ins = hv.pooled_stats([hv.pose_errors(X, Y, p, cfg.mode, objp, K, dist) for p in train])
        r = {
            "X": X,
            "metric_own": rep["metric_mean"],
            "n_used": rep["n_used"],
            "n_total": rep["n_total"],
            "algorithm": rep["algorithm"],
            "consistency_all_train": hv.legacy_consistency(X, train, cfg.mode, "depth" if s == "depth" else "pnp"),
            "in_sample": {"e2d": ins["e2d"], "e3d": ins["e3d"]},
        }
        if loo:
            errs = []
            for k, p in enumerate(train):
                _progress(f"legacy LOO [{pm}] {k + 1}/{len(train)} ({p.name})")
                _, Xi, Yi = solve(exclude=p.name)
                errs.append(hv.pose_errors(Xi, Yi, p, cfg.mode, objp, K, dist))
            st = hv.pooled_stats(errs)
            r["loo"] = {k: st[k] for k in ("e2d", "e3d", "ez", "exy")}
        out[s] = r
    return out


def legacy_table(legacy: dict, new: dict) -> tuple:
    """legacy vs v2 비교표 (markdown 문자열, csv 행)."""
    rows = []
    for s, r in legacy.items():
        rows.append(("legacy-" + ("pointcloud" if s == "depth" else "pnp"), s, r, True))
    for s, r in new["sources"].items():
        rows.append(("v2-" + s, s, r, False))
    md = ["\n## legacy vs v2 비교\n"]
    md.append(
        "legacy 의 '자기 일관성'은 greedy 로 고른 포즈만으로 잰 값(괄호 안 = 사용 포즈 수), '전체'는 v2 학습 포즈 전체로 다시 잰 값이다. LOO 는 둘 다 같은 평가 데이터(v2 의 u, q)로 잰다.\n"
    )
    md.append(
        "| 방식 | X 이동 (mm) | v2 같은 소스와 ΔX (mm / °) | 자기 일관성 mm | 일관성(전체) mm | in-sample 2D px | in-sample 3D mm | LOO 2D RMS / p95 px | LOO 3D RMS / p95 mm |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    csv_rows = []
    for label, s, r, is_leg in rows:
        X = r["X"] if is_leg else np.array(r["X"]["matrix"])
        t = X[:3, 3]
        ref = new["sources"].get(s)
        if ref is not None:
            Xr = np.array(ref["X"]["matrix"])
            dt = float(np.linalg.norm(X[:3, 3] - Xr[:3, 3]))
            dr = hv.rot_angle_deg(Xr[:3, :3], X[:3, :3])
        else:
            dt = dr = float("nan")
        if is_leg:
            own = f"{r['metric_own']:.3f} ({r['n_used']}/{r['n_total']})"
            allc = r["consistency_all_train"]
        else:
            own = "—"
            ins = r["in_sample"]
            allc = ins["legacy_consistency_mm_depthB"] if s == "depth" else ins["legacy_consistency_mm_pnpB"]
        ins = r["in_sample"]
        lo = r.get("loo")
        md.append(
            f"| {label} | {t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f} | {hv._f(dt)} / {hv._f(dr, 4)} | {own} | {hv._f(allc)} | "
            f"{hv._f(ins['e2d']['rms'])} | {hv._f(ins['e3d']['rms'])} | "
            + (
                f"{hv._f(lo['e2d']['rms'])} / {hv._f(lo['e2d']['p95'])} | {hv._f(lo['e3d']['rms'])} / {hv._f(lo['e3d']['p95'])} |"
                if lo
                else "— | — |"
            )
        )
        csv_rows.append(
            {
                "method": label,
                "tx": t[0],
                "ty": t[1],
                "tz": t[2],
                "dX_vs_v2_mm": dt,
                "dR_vs_v2_deg": dr,
                "consistency_own_mm": r["metric_own"] if is_leg else "",
                "consistency_all_mm": allc,
                "insample_2d_rms_px": ins["e2d"]["rms"],
                "insample_3d_rms_mm": ins["e3d"]["rms"],
                "loo_2d_rms_px": lo["e2d"]["rms"] if lo else "",
                "loo_2d_p95_px": lo["e2d"]["p95"] if lo else "",
                "loo_3d_rms_mm": lo["e3d"]["rms"] if lo else "",
                "loo_3d_p95_mm": lo["e3d"]["p95"] if lo else "",
            }
        )
    return "\n".join(md) + "\n", csv_rows


def main(argv=None) -> int:
    a = _parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    session = Path(a.session)
    if not session.is_dir():
        print(f"세션 폴더가 없습니다: {session}", file=sys.stderr)
        return 2
    bw, bh = (int(x) for x in a.board.lower().split("x"))
    sources = hv.SOURCES if a.source == "compare" else (a.source,)
    if a.final_source and a.final_source not in sources:
        sources = tuple(sorted(set(sources) | {a.final_source}, key=hv.SOURCES.index))
    mode, mode_origin = _resolve_mode(session, a.mode)
    if mode_origin == "default":
        print(MODE_DEFAULT_WARNING, file=sys.stderr)
    cfg = hv.HandEyeConfig(
        board_size=(bw, bh),
        square_size=a.square,
        mode=mode,
        sources=tuple(sources),
        depth_plane=a.depth_plane,
        plane_ransac_thresh_mm=a.plane_thresh,
        pnp_rms_factor=a.pnp_rms_factor,
        max_nan_ratio=a.max_nan_ratio,
        f_scale_px=a.f_scale_px,
        f_scale_mm=a.f_scale_mm,
        f_scale_hybrid=a.f_scale_hybrid,
        sigma_px=a.sigma_px,
        sigma_mm=a.sigma_mm,
        loo=not a.no_loo,
        test_poses=tuple(int(x) for x in a.test_poses.split(",") if x.strip()),
        bootstrap=a.bootstrap,
        learning_curve=a.learning_curve,
        opencv_baseline=a.opencv_baseline,
        lc_reps=a.lc_reps,
        seed=a.seed,
        sane_loo_mm=a.max_loo_mm,
        sane_loo_px=a.max_loo_px,
    )
    if a.opencv_baseline and a.no_loo:
        print("--opencv-baseline 은 LOO 와 비교하는 기능이라 --no-loo 와 함께 쓸 수 없습니다.", file=sys.stderr)
        return 2
    out_dir = Path(a.out) if a.out else session / "handeye_v2"
    t0 = time.time()
    _progress(f"세션 {session} — 모드 {cfg.mode}, 소스 {', '.join(cfg.sources)}, 방법 {a.method}")

    if a.method == "legacy":
        data = hv.load_session(str(session), cfg)
        leg = run_legacy(session, cfg, data, cfg.sources, cfg.loo)
        sys.stderr.write("\n")
        for s, r in leg.items():
            lo = r.get("loo")
            print(
                f"[legacy-{LEGACY_POSE_METHOD[s]}] 자기 일관성 {r['metric_own']:.3f} mm ({r['n_used']}/{r['n_total']}), "
                f"X t = {np.round(r['X'][:3, 3], 2).tolist()}" + (f", LOO 2D {lo['e2d']['rms']:.3f} px / 3D {lo['e3d']['rms']:.3f} mm" if lo else "")
            )
        return 0

    res = hv.run(str(session), cfg, progress=_progress)
    J = res["json"]
    J["config"]["mode_origin"] = mode_origin
    extra_md = f"\n{MODE_DEFAULT_WARNING}\n" if mode_origin == "default" else ""
    if a.method == "both":
        leg = run_legacy(session, cfg, res["data"], cfg.sources, cfg.loo)
        md, rows = legacy_table(leg, J)
        extra_md = md
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "legacy_comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        J["legacy_comparison"] = rows
    paths = hv.write_outputs(res, str(out_dir), extra_md)
    sys.stderr.write("\n")

    print(hv.render_report(J) + extra_md)
    print(f"출력: {out_dir}  ({time.time() - t0:.0f}s)")

    if a.final_source:
        blockers = hv.save_blockers(J, a.final_source, cfg)
        if mode_origin == "default" and blockers:
            blockers.append("모드가 근거 없는 기본값(eye_to_hand)")
        if blockers and not a.force:
            print(f"❌ '{a.final_source}' 결과를 저장하지 않았습니다 (calibration_result.json 그대로):", file=sys.stderr)
            for b in blockers:
                print(f"   - {b}", file=sys.stderr)
            print(f"   {hv.mode_hint(cfg)}. 그래도 저장하려면 --force", file=sys.stderr)
            return 1
        if blockers:
            print(f"⚠ --force: 다음 문제가 있지만 저장합니다 — {'; '.join(blockers)}", file=sys.stderr)
        X = np.array(J["sources"][a.final_source]["X"]["matrix"])
        extra = {
            "method": "handeye_v2",
            "source": a.final_source,
            "Y": J["sources"][a.final_source]["Y"]["matrix"],
            "loo": J["sources"][a.final_source].get("loo"),
            "report": paths["report"],
        }
        path, backup = hv.save_final_calibration(str(session), X, cfg.mode, extra)
        print(f"✅ '{a.final_source}' 결과를 {path} 에 저장" + (f" (기존 파일 백업: {backup})" if backup else ""))
    else:
        v = J.get("verdict", {})
        rec = v.get("recommend")
        print(
            "calibration_result.json 은 바꾸지 않았습니다. 위 비교를 보고 쓸 소스를 정해 "
            f"--final-source {rec or '<pnp|depth|hybrid>'} 로 다시 실행하세요."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
