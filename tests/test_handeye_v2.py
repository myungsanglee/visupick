"""handeye_v2.py 테스트 — 정답 X, Y 를 아는 합성 데이터로 검증 (하드웨어·실데이터 불필요).

허용오차의 근거 (tests/handeye_synth.make_poses 기본값: 포즈 20개, 코너 48개,
2D 노이즈 σ=0.3 px, depth 노이즈 σ=1 mm(광선 방향), 거리 500~800 mm):
  30개 시드 몬테카를로에서 X 오차는 세 소스 모두
    이동 RMS ≈ 0.10 mm (최대 0.21 mm), 회전 RMS ≈ 0.010° (최대 0.018°)
  였다. 허용오차는 RMS 의 5배 = 이동 0.5 mm, 회전 0.05° 로 잡았다 — 30회 최댓값의 2배 이상이라
  정상 동작에서 우연히 실패하지 않고, 모델 식(M_i, 역행렬 방향)을 틀리면 오차가 수십~수백 mm 가
  되므로 확실히 잡힌다. 시드가 고정이라 결과는 매번 같다.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))

import handeye_synth as hs  # noqa: E402
import handeye_v2 as hv  # noqa: E402

TOL_T_MM = 0.5
TOL_R_DEG = 0.05
OBJP = hv.board_points(hs.BOARD, hs.SQUARE)


def _cfg(mode="eye_to_hand", **kw):
    return hv.HandEyeConfig(board_size=hs.BOARD, square_size=hs.SQUARE, mode=mode, **kw)


def _fit_all(poses, cfg):
    fits = {s: hv.fit_source(poses, s, cfg, hs.K, hs.DIST, OBJP) for s in ("pnp", "depth")}
    sg = hv.estimate_sigmas(fits, poses, cfg, hs.K, hs.DIST, OBJP)
    fits["hybrid"] = hv.fit_source(poses, "hybrid", cfg, hs.K, hs.DIST, OBJP, sg)
    return fits, sg


# ------------------------------------------------------------------ 기하 유틸


class TestGeometry:
    def test_project_points_matches_opencv(self):
        rng = np.random.default_rng(0)
        P = np.column_stack([rng.uniform(-200, 200, 100), rng.uniform(-150, 150, 100), rng.uniform(400, 900, 100)])
        ref, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), hs.K, hs.DIST)
        assert np.allclose(hv.project_points(P, hs.K, hs.DIST), ref.reshape(-1, 2), atol=1e-9)

    def test_inv_T_batched(self):
        T = np.stack([hv.make_T(Rotation.random(random_state=i).as_matrix(), [i, 2 * i, 3]) for i in range(4)])
        assert np.allclose(hv.inv_T(T) @ T, np.eye(4), atol=1e-12)

    def test_bilinear_exact_on_linear_field_and_nan(self):
        H, W = 20, 30
        vv, uu = np.mgrid[0:H, 0:W].astype(float)
        xyz = np.stack([2 * uu + 1, 3 * vv - 2, uu + vv], axis=-1)  # 선형 → bilinear 가 정확해야 함
        uv = np.array([[3.25, 4.75], [10.5, 10.5]])
        expect = np.stack([2 * uv[:, 0] + 1, 3 * uv[:, 1] - 2, uv[:, 0] + uv[:, 1]], axis=-1)
        assert np.allclose(hv.bilinear_xyz(xyz, uv), expect)
        xyz[5, 4] = np.nan  # (3.25, 4.75) 의 이웃 4픽셀 중 하나
        out = hv.bilinear_xyz(xyz, np.vstack([uv, [[-0.5, 3.0]]]))
        assert np.isnan(out[0]).all(), "이웃 하나라도 NaN 이면 NaN"
        assert not np.isnan(out[1]).any()
        assert np.isnan(out[2]).all(), "이미지 밖은 NaN"

    def test_kabsch_and_chordal_mean(self):
        T = hv.make_T(Rotation.from_euler("xyz", [10, -20, 170], degrees=True).as_matrix(), [5, -7, 600])
        dst = OBJP @ T[:3, :3].T + T[:3, 3]
        Te, rmse = hv.kabsch(OBJP, dst)
        assert np.allclose(Te, T, atol=1e-9) and rmse < 1e-9
        R0 = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        Rs = [R0 @ Rotation.from_rotvec(v).as_matrix() for v in ([0.01, 0, 0], [-0.01, 0, 0], [0, 0.02, 0], [0, -0.02, 0])]
        assert hv.rot_angle_deg(hv.chordal_mean_rotation(Rs), R0) < 1e-6

    def test_ransac_plane_ignores_outliers(self):
        rng = np.random.default_rng(1)
        pts = np.column_stack([rng.uniform(0, 100, 2000), rng.uniform(0, 100, 2000), rng.normal(0, 0.2, 2000)])
        pts = np.vstack([pts, rng.uniform(5, 50, (300, 3))])  # 평면 밖 잡점
        pl = hv.fit_plane_ransac(pts, 1.0, rng)
        assert abs(abs(pl["normal"][2]) - 1) < 1e-3
        assert 0.8 < pl["inlier_ratio"] < 0.9


# ------------------------------------------------------------------ 정답 복원 (12단계)


class TestRecovery:
    @pytest.mark.parametrize("mode", ["eye_to_hand", "eye_in_hand"])
    def test_each_source_recovers_truth(self, mode):
        poses, X, Y = hs.make_poses(mode=mode, seed=3)
        fits, sg = _fit_all(poses, _cfg(mode))
        for s, f in fits.items():
            assert np.linalg.norm(f.X[:3, 3] - X[:3, 3]) < TOL_T_MM, s
            assert hv.rot_angle_deg(X[:3, :3], f.X[:3, :3]) < TOL_R_DEG, s
            assert np.linalg.norm(f.Y[:3, 3] - Y[:3, 3]) < TOL_T_MM, s
            assert f.converged, f"{s}: 5개 초기값이 한 해로 모여야 함 (ΔX {f.max_dt_mm} mm, {f.max_dr_deg}°)"
        # hybrid σ 추정 = 넣은 노이즈 (2D 성분 0.3 px, 3D 성분 ≈ 1/√3 mm — 노이즈가 광선 방향 한 축이라)
        assert sg[0] == pytest.approx(0.3, rel=0.15)
        assert sg[1] == pytest.approx(1 / math.sqrt(3), rel=0.15)

    def test_wrong_mode_does_not_fit(self):
        """모드(M_i 방향)를 틀리면 잔차가 커져야 한다 — 모델 식을 실제로 쓰고 있다는 확인."""
        poses, X, _ = hs.make_poses(mode="eye_to_hand", seed=3)
        good = hv.fit_source(poses, "depth", _cfg("eye_to_hand"), hs.K, hs.DIST, OBJP)
        bad = hv.fit_source(poses, "depth", _cfg("eye_in_hand"), hs.K, hs.DIST, OBJP)
        assert bad.cost > 100 * good.cost

    def test_huber_limits_one_bad_pose(self):
        """로봇 포즈 하나가 5 mm 틀려도(이상치) Huber 덕에 X 가 크게 끌려가지 않는다."""
        poses, X, _ = hs.make_poses(seed=4)
        poses[7].A = poses[7].A.copy()
        poses[7].A[:3, 3] += [5.0, 0.0, 0.0]
        f = hv.fit_source(poses, "depth", _cfg(), hs.K, hs.DIST, OBJP)
        assert np.linalg.norm(f.X[:3, 3] - X[:3, 3]) < 1.0


# ------------------------------------------------------------------ 진단 (9단계)


class TestDiagnostics:
    def test_depth_scale_error_detected(self):
        """depth 에 0.2% 스케일 오차 → 양 끝 코너 지표와 ΔZ 기울기가 0.2% 를 잡는다.

        허용오차: 10개 시드에서 양 끝 지표 0.201±0.018%, ΔZ 기울기는 시드당 σ≈0.094% (30개 시드)
        → 각각 ±0.06% (≈3σ), ±0.3% (≈3σ).
        """
        poses, _, _ = hs.make_poses(depth_scale=0.002, seed=5)
        ds = hv.depth_scale_check(poses, hs.BOARD, hs.SQUARE)
        pv = hv.pnp_vs_depth(poses, OBJP)
        assert ds["span_scale_error_pct"] == pytest.approx(0.2, abs=0.06)
        assert pv["dz_vs_z"]["slope_pct"] == pytest.approx(0.2, abs=0.3)
        # 스케일 오차가 없으면 0 근처
        poses0, _, _ = hs.make_poses(depth_scale=0.0, seed=5)
        assert hv.depth_scale_check(poses0, hs.BOARD, hs.SQUARE)["span_scale_error_pct"] == pytest.approx(0.0, abs=0.06)

    def test_adjacent_metric_biased_by_noise(self):
        """인접 코너 지표는 깊이 노이즈로 위로 치우친다 — 기대값 ≈ E[δ²]/(2L²) = 2σ²/(2·25²) = 0.16% (σ=1mm).
        이 치우침 때문에 양 끝 지표를 함께 낸다 (docs/hand_eye_calibration.md §7.9)."""
        poses, _, _ = hs.make_poses(depth_scale=0.0, depth_noise=1.0, seed=5)
        ds = hv.depth_scale_check(poses, hs.BOARD, hs.SQUARE)
        assert ds["scale_error_pct"] == pytest.approx(0.16, abs=0.06)
        assert abs(ds["span_scale_error_pct"]) < 0.06

    def test_pose_diversity_warns_on_small_rotations(self):
        poses, _, _ = hs.make_poses(seed=6)
        assert hv.pose_diversity(poses)["n_poses"] == 20
        same = [hv.PoseObs(**{**p.__dict__}) for p in poses[:5]]
        for p in same:
            p.A = poses[0].A.copy()
        w = hv.pose_diversity(same)["warnings"]
        assert any("< 10" in x for x in w) and any("30°" in x for x in w)

    def test_intrinsics_vs_pointcloud_zero_when_consistent(self):
        poses, _, _ = hs.make_poses(depth_noise=0.0, px_noise=0.0, seed=7)
        assert hv.intrinsics_vs_pointcloud(poses, hs.K, hs.DIST)["max"] < 1e-6


# ------------------------------------------------------------------ 검증 절차 (6~8, 10단계)


class TestValidation:
    def test_loo_flags_but_keeps_bad_pose(self):
        poses, _, _ = hs.make_poses(n=10, seed=8)
        poses[3].A = poses[3].A.copy()
        poses[3].A[:3, 3] += [0.0, 8.0, 0.0]  # 이 포즈만 로봇 위치 8 mm 틀림
        rows = hv.leave_one_out(poses, "depth", _cfg(), hs.K, hs.DIST, OBJP)
        assert len(rows) == 10, "자동 제거하지 않는다"
        flagged = [r["pose"] for r in rows if r.get("flag_3d")]
        # 중앙값+3·MAD 는 포즈가 적으면 MAD 가 작아 다른 포즈도 걸릴 수 있다 — 틀린 포즈가 걸리고 가장 큰지만 본다
        assert "pose_004" in flagged
        assert max(rows, key=lambda r: r["e3d_rms"])["pose"] == "pose_004"

    def test_mad_flags(self):
        assert hv.mad_flags([1.0, 1.1, 0.9, 1.0, 5.0]) == [False, False, False, False, True]

    def test_bootstrap_sigma_reasonable(self):
        poses, X, _ = hs.make_poses(seed=9)
        cfg = _cfg(bootstrap=40)
        f = hv.fit_source(poses, "depth", cfg, hs.K, hs.DIST, OBJP)
        b = hv.bootstrap(poses, "depth", cfg, hs.K, hs.DIST, OBJP, f)
        # 몬테카를로 X 이동 오차 RMS 0.1 mm 와 같은 자릿수여야 한다
        assert 0.02 < b["t_sigma_norm_mm"] < 0.5
        assert b["rot_sigma_deg"] < 0.05

    def test_learning_curve_shape(self):
        poses, _, _ = hs.make_poses(n=12, seed=10)
        cfg = _cfg(lc_min=6, lc_step=3, lc_reps=2)
        rows = hv.learning_curve(poses, "depth", cfg, hs.K, hs.DIST, OBJP)
        assert [r["n"] for r in rows] == [6, 9]
        assert all(0 < r["e3d_mean"] < 3.0 for r in rows)  # 노이즈 1 mm → 빠진 포즈 3D 오차는 mm 수준

    def test_opencv_baseline_worse_than_refined(self):
        """기준선(정밀화 없는 calibrateHandEye)은 같은 LOO 에서 v2 보다 나빠야 한다 — 차이가 정밀화의 몫."""
        poses, _, _ = hs.make_poses(n=12, seed=11)
        cfg = _cfg()
        b = hv.opencv_baseline_loo(poses, "depth", cfg, hs.K, hs.DIST, OBJP)
        assert set(b["solvers"]) <= set(hv.SOLVERS) and b["best_3d"] in b["solvers"]
        assert all(v["n_folds"] == 12 for v in b["solvers"].values())
        rows = hv.leave_one_out(poses, "depth", cfg, hs.K, hs.DIST, OBJP)
        v2 = hv.pooled_stats([r["errors"] for r in rows])["e3d"]["rms"]
        assert v2 < b["solvers"][b["best_3d"]]["e3d"]["rms"]

    def test_verdict_rules(self):
        def c(a2, a3):
            return {"e2d": {"rms": a2}, "e3d": {"rms": a3}}

        assert hv.verdict({"pnp": c(0.3, 1.0), "depth": c(0.5, 1.2)})["recommend"] == "pnp"
        v = hv.verdict({"pnp": c(0.3, 1.2), "depth": c(0.5, 1.0)})
        assert v["recommend"] is None and "계통 오차" in v["text"]
        v = hv.verdict({"pnp": c(0.3, 1.2), "depth": c(0.5, 1.1), "hybrid": c(0.4, 1.0)})
        assert v["recommend"] is None and "물리 검증" in v["text"]


# ------------------------------------------------------------------ 끝-대-끝: 렌더링한 세션 → 로드 → 실행 → 출력


class TestEndToEnd:
    def test_session_run_and_outputs(self, tmp_path):
        X, Y, _ = hs.write_session(tmp_path / "s", n=12, nan_pose=5)
        cfg = _cfg(bootstrap=10, test_poses=(12,))
        res = hv.run(str(tmp_path / "s"), cfg, progress=lambda m: None)
        J = res["json"]
        assert J["excluded"] == [{"pose": "pose_005", "reason": "point cloud 코너 결측 100% > 20%"}]
        assert J["test_poses"] == ["pose_012"] and "pose_012" not in J["train_poses"]
        for s in ("pnp", "depth", "hybrid"):
            r = J["sources"][s]
            assert np.linalg.norm(np.array(r["X"]["t_mm"]) - X[:3, 3]) < TOL_T_MM
            assert {"loo", "test", "bootstrap", "in_sample"} <= set(r)
        paths = hv.write_outputs(res, str(tmp_path / "out"))
        assert {"result", "loo_per_pose", "cross_eval", "report"} <= set(paths)
        assert json.loads(Path(paths["result"]).read_text())["n_train"] == 10
        assert "교차 평가" in Path(paths["report"]).read_text()

    def test_cli_both_and_final_source(self, tmp_path):
        """CLI: legacy 와 나란히 비교 + --final-source 로 calibration_result.json 저장(기존 파일 백업)."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import handeye_calib

        sess = tmp_path / "s"
        X, _, _ = hs.write_session(sess, n=10, seed=2)
        (sess / "calibration_result.json").write_text(json.dumps({"transformation_matrix": np.eye(4).tolist(), "mode": "eye_to_hand"}))
        rc = handeye_calib.main(["--session", str(sess), "--method", "both", "--source", "depth", "--bootstrap", "0", "--final-source", "depth"])
        assert rc == 0
        out = json.loads((sess / "calibration_result.json").read_text())
        assert out["mode"] == "eye_to_hand" and out["source"] == "depth" and out["method"] == "handeye_v2"
        assert np.linalg.norm(np.array(out["transformation_matrix"])[:3, 3] - X[:3, 3]) < TOL_T_MM
        assert np.allclose(json.loads((sess / "calibration_result.legacy.json").read_text())["transformation_matrix"], np.eye(4))
        assert (sess / "handeye_v2" / "legacy_comparison.csv").exists()

    def test_cli_opencv_baseline(self, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import handeye_calib

        sess = tmp_path / "s"
        hs.write_session(sess, n=8, seed=3)
        rc = handeye_calib.main(["--session", str(sess), "--source", "depth", "--bootstrap", "0", "--opencv-baseline"])
        assert rc == 0
        assert (sess / "handeye_v2" / "opencv_baseline.csv").exists()
        assert "OpenCV 기준선 대비" in (sess / "handeye_v2" / "report.md").read_text()
        assert not (sess / "calibration_result.json").exists()  # --final-source 없으면 안 쓴다
        assert handeye_calib.main(["--session", str(sess), "--no-loo", "--opencv-baseline"]) == 2

    def test_cli_wrong_mode_refuses_save(self, tmp_path, capsys):
        """eye_in_hand 세션인데 mode 근거(calibration_result.json)가 없으면 auto 가 eye_to_hand 로 떨어진다.
        그때 (1) 경고를 띄우고 (2) 판정이 '모드 확인' 이 되고 (3) --final-source 저장을 거부해야 한다.
        예전에는 LOO 가 ~60 mm 인 결과를 '✅ 저장' 했다. --force 로만 저장되고, 모드를 맞게 주면 정상 저장."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import handeye_calib

        sess = tmp_path / "s"
        X, _, _ = hs.write_session(sess, n=8, mode="eye_in_hand", seed=1)
        base = ["--session", str(sess), "--source", "depth", "--bootstrap", "0", "--final-source", "depth"]

        assert handeye_calib.main(base) == 1
        err = capsys.readouterr().err
        assert "기본값 eye_to_hand" in err and "저장하지 않았습니다" in err and "--mode eye_in_hand" in err
        assert not (sess / "calibration_result.json").exists()
        J = json.loads((sess / "handeye_v2" / "result.json").read_text())
        assert J["verdict"]["mode_suspect"] and J["verdict"]["recommend"] is None
        assert J["config"]["mode_origin"] == "default"
        assert "기본값 eye_to_hand" in (sess / "handeye_v2" / "report.md").read_text()

        assert handeye_calib.main(base + ["--force"]) == 0
        assert (sess / "calibration_result.json").exists()
        (sess / "calibration_result.json").unlink()

        assert handeye_calib.main(base + ["--mode", "eye_in_hand"]) == 0
        out = json.loads((sess / "calibration_result.json").read_text())
        assert out["mode"] == "eye_in_hand"
        assert np.linalg.norm(np.array(out["transformation_matrix"])[:3, 3] - X[:3, 3]) < TOL_T_MM
        J = json.loads((sess / "handeye_v2" / "result.json").read_text())
        assert "mode_suspect" not in J["verdict"] and J["config"]["mode_origin"] == "arg"

    def test_cli_no_loo_refuses_save(self, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import handeye_calib

        sess = tmp_path / "s"
        hs.write_session(sess, n=8, seed=3)
        base = ["--session", str(sess), "--mode", "eye_to_hand", "--source", "depth", "--bootstrap", "0", "--no-loo", "--final-source", "depth"]
        assert handeye_calib.main(base) == 1
        assert not (sess / "calibration_result.json").exists()
        assert handeye_calib.main(base + ["--force"]) == 0
        assert (sess / "calibration_result.json").exists()


# ------------------------------------------------------------------ 상식선 검사 (save_blockers / check_mode_suspect)


def _fake_J(loo_by_src, converged=True):
    """save_blockers / check_mode_suspect 가 읽는 키만 채운 가짜 결과."""
    srcs = {}
    for s, (e2, e3) in loo_by_src.items():
        r = {"multistart": {"converged": converged, "max_dt_mm": 0.0 if converged else 700.0, "max_dr_deg": 0.0 if converged else 150.0}}
        if e2 is not None:
            r["loo"] = {"e2d": {"rms": e2}, "e3d": {"rms": e3}}
        srcs[s] = r
    return {"sources": srcs, "verdict": {"recommend": "depth", "text": "원래 판정"}}


class TestSanity:
    def test_normal_values_pass(self):
        # 실측 최악값(RealSense v2-pnp 3D 4.38 mm, Zivid legacy 2D 2.7 px)도 통과해야 한다
        J = _fake_J({"pnp": (0.56, 4.38), "depth": (2.7, 2.87)})
        cfg = _cfg()
        hv.check_mode_suspect(J, cfg)
        assert J["verdict"]["recommend"] == "depth" and "mode_suspect" not in J["verdict"]
        assert hv.save_blockers(J, "pnp", cfg) == [] and hv.save_blockers(J, "depth", cfg) == []

    def test_all_sources_bad_marks_mode_suspect(self):
        J = _fake_J({"pnp": (98.0, 60.0), "depth": (98.0, 57.0)})
        hv.check_mode_suspect(J, _cfg())
        v = J["verdict"]
        assert v["mode_suspect"] and v["recommend"] is None
        assert "--mode eye_in_hand" in v["text"] and "원래 판정" in v["text"]

    def test_one_bad_source_is_not_mode_suspect(self):
        J = _fake_J({"pnp": (1.0, 0.6), "depth": (1.2, 25.0)})
        hv.check_mode_suspect(J, _cfg())
        assert "mode_suspect" not in J["verdict"]
        assert hv.save_blockers(J, "depth", _cfg()) == ["LOO 3D RMS 25.00 mm > 10 mm"]

    def test_nan_metric_ignored_and_thresholds_configurable(self):
        J = _fake_J({"pnp": (3.0, float("nan"))})
        assert hv.save_blockers(J, "pnp", _cfg()) == []
        assert hv.save_blockers(J, "pnp", _cfg(sane_loo_px=2.0)) == ["LOO 2D RMS 3.00 px > 2 px"]

    def test_unconverged_and_no_loo_block(self):
        J = _fake_J({"depth": (0.1, 0.2)}, converged=False)
        assert any("미수렴" in b for b in hv.save_blockers(J, "depth", _cfg()))
        J = _fake_J({"depth": (None, None)})
        assert any("--no-loo" in b for b in hv.save_blockers(J, "depth", _cfg()))


# ------------------------------------------------------------------ legacy 회귀 (리팩터링 중 발견한 버그)


class TestLegacyNames:
    def test_removed_pose_names_aligned_after_detection_failure(self, tmp_path):
        """코너 검출에 실패한 포즈가 있으면 옛 코드는 greedy 제외 포즈 '이름'을 한 칸씩 밀려 보고했다
        (troubleshooting 4.8). 로봇 포즈를 15mm 틀린 pose_010 이 제외 목록 맨 앞에 정확히 나와야 한다."""
        import calibration as calib

        d = tmp_path / "s"
        hs.write_session(d, n=14, seed=1)
        cv2.imwrite(str(d / "pose_003" / "image.png"), np.full((800, 1280, 3), 128, np.uint8))  # 검출 실패
        t = json.loads((d / "pose_010" / "tcp.json").read_text())
        t["x"] += 15.0
        (d / "pose_010" / "tcp.json").write_text(json.dumps(t))
        r = calib.compute_hand_eye(str(d), hs.BOARD, hs.SQUARE, "eye_to_hand", "pnp", return_metric=True)
        assert r["removed_poses"][0] == "pose_010"
        assert "pose_003" not in r["removed_poses"] + r["used_poses"]
