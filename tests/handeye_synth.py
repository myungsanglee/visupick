"""handeye_v2 테스트용 합성 데이터 생성기 (정답 X, Y 를 알고 있는 가상 캘리브레이션 세션).

보드 포즈 B_i(카메라에서 본 보드)를 먼저 무작위로 만들고, 모델 B_i = X⁻¹·M_i·Y 를 거꾸로 풀어
로봇 포즈 A_i 를 정한다 — 그래야 모든 포즈에서 보드가 화면 안, 카메라 앞에 있다.
  eye_to_hand: M_i = A_i  → A_i = X·B_i·Y⁻¹
  eye_in_hand: M_i = A_i⁻¹ → A_i = (X·B_i·Y⁻¹)⁻¹
"""

import numpy as np
from scipy.spatial.transform import Rotation

import handeye_v2 as hv

K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 400.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.05, 0.02, 0.0005, -0.0003, 0.0])
BOARD = (8, 6)
SQUARE = 25.0


def true_XY(mode: str):
    if mode == "eye_to_hand":
        # base←cam: 카메라가 base 위 900mm 에서 아래를 봄 (회전 ~180°) — 실제 데이터와 같은 상황
        X = hv.make_T(Rotation.from_euler("xyz", [178.0, 1.5, -2.0], degrees=True).as_matrix(), [150.0, 800.0, 900.0])
        # TCP←board: 보드가 툴 끝에서 조금 떨어져 붙어 있음
        Y = hv.make_T(Rotation.from_euler("xyz", [3.0, -2.0, 91.0], degrees=True).as_matrix(), [-60.0, 40.0, 25.0])
    else:
        # TCP←cam: 카메라가 툴 옆에 붙어 있음
        X = hv.make_T(Rotation.from_euler("xyz", [2.0, -3.0, 90.0], degrees=True).as_matrix(), [60.0, -30.0, 80.0])
        # base←board: 보드가 작업대 위에 놓임
        Y = hv.make_T(Rotation.from_euler("xyz", [1.0, 2.0, 30.0], degrees=True).as_matrix(), [500.0, 100.0, 50.0])
    return X, Y


def make_poses(n=20, mode="eye_to_hand", px_noise=0.3, depth_noise=1.0, depth_scale=0.0, seed=0):
    """(poses, X_true, Y_true). depth_noise 는 광선 방향(깊이) σ mm, depth_scale 은 q 전체에 곱하는 오차(0.002 = 0.2%)."""
    rng = np.random.default_rng(seed)
    X, Y = true_XY(mode)
    objp = hv.board_points(BOARD, SQUARE)
    c = objp.mean(axis=0)
    poses = []
    for i in range(n):
        R = Rotation.from_euler("zxy", [rng.uniform(-60, 60), rng.uniform(-35, 35), rng.uniform(-35, 35)], degrees=True).as_matrix()
        target = np.array([rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(500, 800)])
        B = hv.make_T(R, target - R @ c)
        AXY = X @ B @ hv.inv_T(Y)
        A = AXY if mode == "eye_to_hand" else hv.inv_T(AXY)
        P = objp @ B[:3, :3].T + B[:3, 3]
        u = hv.project_points(P, K, DIST) + rng.normal(0.0, px_noise, (len(P), 2))
        z_noisy = P[:, 2] + rng.normal(0.0, depth_noise, len(P))
        q = P * (z_noisy / P[:, 2])[:, None] * (1.0 + depth_scale)
        pnp = hv.solve_pnp(objp, u, K, DIST)
        Bd, rmse = hv.kabsch(objp, q)
        poses.append(
            hv.PoseObs(
                name=f"pose_{i + 1:03d}",
                number=i + 1,
                A=A,
                u=u,
                B_pnp=pnp[0],
                pnp_rms=pnp[1],
                q_raw=q.copy(),
                q=q,
                B_depth=Bd,
                depth_rmse=rmse,
                nan_ratio=0.0,
            )
        )
    return poses, X, Y


def write_session(root, n=12, mode="eye_to_hand", seed=0, nan_pose=None, size=(1280, 800)):
    """디스크에 가상 세션을 만든다: pose_NNN/{tcp.json, image.png, pointcloud_xyz.npy} + intrinsics.json.

    이미지는 보드 텍스처를 호모그래피로 실제 렌더링하므로 코너 검출·subpixel·bilinear 보간·필터까지
    load_session 의 전 경로를 거친다. 왜곡은 0 (warpPerspective 로 렌더링하기 위해).
    nan_pose: 이 번호 포즈의 point cloud 를 대부분 NaN 으로 만들어 결측 필터를 시험한다.
    """
    import json
    from pathlib import Path

    import cv2

    from calibration import homogeneous_to_tcp

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, Y = true_XY(mode)
    W, H = size
    Kc = np.array([[900.0, 0.0, W / 2], [0.0, 900.0, H / 2], [0.0, 0.0, 1.0]])
    (root / "intrinsics.json").write_text(json.dumps({"camera_matrix": Kc.tolist(), "dist_coeffs": [0.0] * 5}))
    # 보드 텍스처: 9×7 칸(내부 코너 8×6) + 흰 여백 1칸. 8 px/mm
    ppm = 8.0
    sq = SQUARE
    tw, th = int((9 + 2) * sq * ppm), int((7 + 2) * sq * ppm)
    tex = np.full((th, tw), 255, np.uint8)
    for r in range(7):
        for c in range(9):
            if (r + c) % 2 == 0:
                y0, x0 = int((r + 1) * sq * ppm), int((c + 1) * sq * ppm)
                tex[y0 : y0 + int(sq * ppm), x0 : x0 + int(sq * ppm)] = 0
    # 텍스처 픽셀 → 보드 mm (원점 = 첫 내부 코너 = 칸 (1,1) 의 오른쪽 아래 꼭짓점)
    S = np.array([[1 / ppm, 0, -2 * sq], [0, 1 / ppm, -2 * sq], [0, 0, 1]])
    objp = hv.board_points(BOARD, SQUARE)
    c = objp.mean(axis=0)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], np.ones_like(uu)], axis=-1)
    truth = []
    for i in range(n):
        R = Rotation.from_euler("zxy", [rng.uniform(-40, 40), rng.uniform(-30, 30), rng.uniform(-30, 30)], degrees=True).as_matrix()
        target = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(550, 750)])
        B = hv.make_T(R, target - R @ c)
        AXY = X @ B @ hv.inv_T(Y)
        A = AXY if mode == "eye_to_hand" else hv.inv_T(AXY)
        Hm = Kc @ np.column_stack([R[:, 0], R[:, 1], B[:3, 3]]) @ S
        img = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=128)
        img = np.clip(img.astype(np.float64) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        # point cloud: 각 픽셀 광선과 보드 평면의 교점 (보드 밖은 NaN)
        nrm = R[:, 2]
        lam = (nrm @ B[:3, 3]) / (rays @ nrm)
        xyz = rays * lam[..., None]
        loc = (xyz - B[:3, 3]) @ R  # 보드 좌표
        inside = (loc[..., 0] > -2 * sq) & (loc[..., 0] < 9 * sq) & (loc[..., 1] > -2 * sq) & (loc[..., 1] < 7 * sq)
        xyz[~inside] = np.nan
        xyz[..., 2] += np.where(inside, rng.normal(0, 0.3, inside.shape), 0)
        if nan_pose == i + 1:
            xyz[: int(H * 0.8)] = np.nan
        pd = root / f"pose_{i + 1:03d}"
        pd.mkdir(parents=True)
        tcp = homogeneous_to_tcp(A)
        (pd / "tcp.json").write_text(json.dumps(tcp))
        cv2.imwrite(str(pd / "image.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        np.save(str(pd / "pointcloud_xyz.npy"), xyz.astype(np.float32))
        truth.append(B)
    return X, Y, truth
