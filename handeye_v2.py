"""
Hand-eye 캘리브레이션 v2 (순수 모듈 — Qt 무의존)
================================================
기존 방식(calibration.compute_hand_eye = legacy)과 무엇이 다른가:

  legacy: 솔버 5종 중 "자기 일관성"이 가장 좋은 X 를 고르고 → X 만 정밀화 →
          일관성이 나쁜 포즈를 greedy 로 빼 가며 지표를 낮춘다.
          → 지표가 학습 데이터 자신으로 계산되고(in-sample), 그 지표로 포즈를 골라내므로
            "0.15 mm" 같은 숫자가 실제 정확도를 과대평가한다.
  v2:     X 와 Y(보드가 붙은 곳 기준 보드 자세)를 **함께** 원시 관측(2D 코너 픽셀 /
          3D 코너 점)에 직접 맞추고, 포즈를 빼지 않으며, 정확도는 **빠진 포즈로만**
          잰다(leave-one-out). 불확도는 bootstrap 으로 잰다.

표기 (자세한 유도: docs/hand_eye_calibration.md §7)
  A_i : base←TCP (로봇 포즈, calibration.tcp_to_homogeneous — 변경 없음)
  B_i : cam←board (보드 포즈 관측)
  p_k : 보드 좌표계 코너 3D 점,  u_ik : 2D 코너(subpixel),  q_ik : point cloud 코너 3D 점(cam)
  eye_to_hand (카메라 고정, 보드가 그리퍼에):  X = base←cam,     Y = TCP←board,  B_i = X⁻¹·A_i·Y
  eye_in_hand (카메라가 그리퍼에, 보드 고정):  X = TCP←cam(=gripper←cam), Y = base←board, B_i = X⁻¹·A_i⁻¹·Y
  → 둘을 M_i = A_i (eye_to_hand) / A_i⁻¹ (eye_in_hand) 로 묶어 B_i = X⁻¹·M_i·Y 하나로 처리한다.
  코너 예측(카메라 좌표계): P_ik = X⁻¹·M_i·Y·p_k

관측 소스 (source)
  pnp    : B_i = solvePnP. 잔차 = projectPoints(P_ik) − u_ik  (px)
  depth  : q_ik = point cloud 를 u_ik 에서 bilinear 보간, B_i = Kabsch(p, q). 잔차 = q_ik − P_ik (mm)
           (depth_plane=True 면 q_ik 를 보드 영역 RANSAC 평면에 직교 투영해서 사용)
  hybrid : 2D 잔차/σ_px 와 3D 잔차/σ_mm 를 함께 최소화

이 모듈은 계산만 한다. 실행/출력은 tools/handeye_calib.py.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibration import _evaluate_hand_eye, homogeneous_to_tcp, tcp_to_homogeneous

logger = logging.getLogger(__name__)

try:  # 선택 의존성 (scikit-learn 이 함께 설치함) — 없으면 제한 없이 돈다
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    _threadpool_limits = None


def _single_thread(fn):
    """BLAS 스레드를 1개로 제한해 실행.

    이 모듈의 연산은 (N,4,4) 같은 아주 작은 행렬의 반복이라, OpenBLAS 가 코어 수(48)만큼
    스레드를 띄우면 동기화 비용만 커진다. 실측: 같은 테스트가 3.9 s → 2.1 s, CPU 사용량은
    2분 22초 → 2초 (공유 장비에서 다른 사용자 작업까지 느려지게 하던 낭비).
    """

    @functools.wraps(fn)
    def wrapper(*a, **k):
        ctx = _threadpool_limits(1) if _threadpool_limits else contextlib.nullcontext()
        with ctx:
            return fn(*a, **k)

    return wrapper


SOLVERS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
SOURCES = ("pnp", "depth", "hybrid")
DEPTH_SOURCES = ("depth", "hybrid")


# ============================================================
# 설정
# ============================================================


@dataclass
class HandEyeConfig:
    """v2 설정. 모든 값은 CLI(tools/handeye_calib.py) 플래그로 바꿀 수 있다."""

    board_size: Tuple[int, int] = (8, 6)  # 체커보드 내부 코너 수 (가로, 세로)
    square_size: float = 25.0  # 칸 크기 mm
    mode: str = "eye_to_hand"  # "eye_to_hand" | "eye_in_hand"
    sources: Tuple[str, ...] = SOURCES  # 실행할 소스 (compare = 전부)

    # depth 관측
    depth_plane: bool = False  # 보드 영역 평면에 q 를 직교 투영
    plane_ransac_thresh_mm: float = 1.0  # RANSAC 평면 인라이어 거리
    plane_ransac_iters: int = 300

    # 사전 품질 필터 (hand-eye 결과와 무관한 기준만)
    pnp_rms_factor: float = 3.0  # 이미지별 PnP 재투영 RMS > 배수 × 중앙값 → 제외
    max_nan_ratio: float = 0.2  # point cloud 코너 결측 비율 > 이 값 → 제외
    min_depth_corners: int = 6  # Kabsch 에 필요한 최소 유효 코너

    # 정밀화
    f_scale_px: float = 1.0  # Huber 임계 (2D, px)
    f_scale_mm: float = 0.5  # Huber 임계 (3D, mm)
    f_scale_hybrid: float = 1.345  # hybrid 는 σ 로 나눈 무차원 잔차 → 표준 Huber 상수(가우시안에서 효율 95%)
    sigma_px: Optional[float] = None  # hybrid 2D 정규화. None = pnp 단일 소스 잔차 RMS 로 추정
    sigma_mm: Optional[float] = None  # hybrid 3D 정규화. None = depth 단일 소스 잔차 RMS 로 추정
    conv_tol_mm: float = 0.01  # multi-start 수렴 판정 (X 이동 차이 최대)
    conv_tol_deg: float = 0.001  # multi-start 수렴 판정 (X 회전 차이 최대)

    # 검증
    loo: bool = True
    test_poses: Tuple[int, ...] = ()  # 테스트셋 포즈 번호 (pose_NNN 의 NNN)
    bootstrap: int = 300
    learning_curve: bool = False
    opencv_baseline: bool = False  # OpenCV calibrateHandEye 단독(정밀화 없음)을 같은 LOO 로 평가 — 비교 기준선
    # 상식선 — LOO RMS 가 이보다 크면 "결과가 정밀하지 않다"가 아니라 "입력이 틀렸다"(모드·보드 크기·포즈 파일)로 본다.
    # 실측 최악값(RealSense 3D 4.8 mm, Zivid 2D 2.7 px — 문서 7.12절)의 약 2배, 모드가 틀린 경우(~60 mm)보다 한참 작게 잡았다.
    # 넘으면 판정에 입력 확인 안내를 붙이고(verdict), --final-source 저장을 거부한다(save_blockers).
    sane_loo_mm: float = 10.0
    sane_loo_px: float = 10.0
    lc_min: int = 6
    lc_step: int = 3
    lc_reps: int = 20
    seed: int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["board_size"] = list(self.board_size)
        d["sources"] = list(self.sources)
        d["test_poses"] = list(self.test_poses)
        return d


# ============================================================
# 기하 유틸
# ============================================================


def board_points(board_size: Tuple[int, int], square_size: float) -> np.ndarray:
    """보드 좌표계 코너 p_k (K,3). 순서는 findChessboardCorners / legacy 와 같다."""
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    return objp * float(square_size)


def inv_T(T: np.ndarray) -> np.ndarray:
    """강체 변환 역행렬 (…,4,4). R⁻¹ = Rᵀ, t⁻¹ = −Rᵀt."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Ti = np.zeros_like(T)
    Ti[..., :3, :3] = np.swapaxes(R, -1, -2)
    Ti[..., :3, 3] = -np.einsum("...ji,...j->...i", R, t)
    Ti[..., 3, 3] = 1.0
    return Ti


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """두 회전 사이 각도(°)."""
    return float(np.degrees(Rotation.from_matrix(Ra.T @ Rb).magnitude()))


def chordal_mean_rotation(Rs: Sequence[np.ndarray]) -> np.ndarray:
    """회전행렬들의 chordal 평균: 합을 SVD 로 SO(3) 에 투영 (det=+1 보정)."""
    S = np.sum(np.asarray(Rs), axis=0)
    U, _, Vt = np.linalg.svd(S)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def nearest_rotation(R: np.ndarray) -> np.ndarray:
    """가장 가까운 회전행렬 (SVD, det=+1). 솔버 출력이 직교가 아니거나(ANDREFF) 반사(det<0)일 때 쓴다."""
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def mean_transform(Ts: Sequence[np.ndarray]) -> np.ndarray:
    """회전은 chordal mean, 이동은 산술 평균."""
    Ts = np.asarray(Ts)
    return make_T(chordal_mean_rotation(Ts[:, :3, :3]), Ts[:, :3, 3].mean(axis=0))


def kabsch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, float]:
    """dst ≈ R·src + t 인 강체 변환(스케일 없음). (4×4, RMSE mm)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cd - R @ cs
    err = np.linalg.norm((src @ R.T + t) - dst, axis=1)
    return make_T(R, t), float(np.sqrt(np.mean(err**2)))


def project_points(P: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """카메라 좌표 3D 점 (…,3) → 픽셀 (…,2). OpenCV 5계수(k1,k2,p1,p2,k3) 모델과 동일.

    정밀화 잔차에서 수천 번 호출되므로 cv2.projectPoints 대신 numpy 로 벡터화했다
    (결과가 같은지는 tests/test_handeye_v2.py 에서 cv2 와 비교한다). 계수가 5개를 넘고
    0 이 아니면(유리 모델 등) cv2 로 넘긴다.
    """
    P = np.asarray(P, dtype=np.float64)
    d = np.ravel(np.asarray(dist, dtype=np.float64))
    if d.size > 5 and np.any(d[5:] != 0):
        uv, _ = cv2.projectPoints(P.reshape(-1, 3), np.zeros(3), np.zeros(3), K, d)
        return uv.reshape(P.shape[:-1] + (2,))
    k1, k2, p1, p2, k3 = (list(d) + [0.0] * 5)[:5]
    x = P[..., 0] / P[..., 2]
    y = P[..., 1] / P[..., 2]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=-1)


def bilinear_xyz(xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """organized point cloud (H,W,3) 를 서브픽셀 위치 uv (K,2) 에서 bilinear 보간 → (K,3).

    픽셀 중심이 정수 좌표(OpenCV·cornerSubPix 규약)다. 이웃 4픽셀 중 하나라도 NaN 이거나
    이미지 밖이면 그 코너는 NaN — 반쪽 데이터로 보간하면 깊이 경계에서 엉뚱한 값이 나오기 때문.
    """
    H, W = xyz.shape[:2]
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    x, y = uv[:, 0], uv[:, 1]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    out = np.full((len(uv), 3), np.nan)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
    if not ok.any():
        return out
    xo, yo = x0[ok], y0[ok]
    wx = (x[ok] - xo)[:, None]
    wy = (y[ok] - yo)[:, None]
    f = xyz.astype(np.float64)
    p00, p10 = f[yo, xo], f[yo, xo + 1]
    p01, p11 = f[yo + 1, xo], f[yo + 1, xo + 1]
    out[ok] = (1 - wx) * (1 - wy) * p00 + wx * (1 - wy) * p10 + (1 - wx) * wy * p01 + wx * wy * p11
    return out  # NaN 은 산술로 자동 전파된다


def board_region_points(xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """검출된 코너의 볼록 껍질 안쪽 픽셀들의 유효 3D 점 (M,3)."""
    H, W = xyz.shape[:2]
    hull = cv2.convexHull(np.round(uv).astype(np.int32).reshape(-1, 1, 2))
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    pts = xyz[mask.astype(bool)].reshape(-1, 3).astype(np.float64)
    return pts[~np.isnan(pts).any(axis=1)]


def fit_plane_ransac(pts: np.ndarray, thresh: float, rng: np.random.Generator, iters: int = 300, max_pts: int = 20000) -> Optional[Dict]:
    """RANSAC 평면 → 인라이어로 SVD 재적합. {centroid, normal, inlier_ratio, rms} 또는 None."""
    if len(pts) < 10:
        return None
    sub = pts[rng.choice(len(pts), max_pts, replace=False)] if len(pts) > max_pts else pts
    best_n, best_c, best_cnt = None, None, -1
    for _ in range(iters):
        s = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        cnt = int((np.abs((sub - s[0]) @ n) < thresh).sum())
        if cnt > best_cnt:
            best_n, best_c, best_cnt = n, s[0], cnt
    if best_n is None:
        return None
    inl = np.abs((pts - best_c) @ best_n) < thresh
    if inl.sum() < 3:
        return None
    P = pts[inl]
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]
    res = (P - c) @ n
    return {"centroid": c, "normal": n, "inlier_ratio": float(inl.mean()), "rms": float(np.sqrt(np.mean(res**2)))}


def project_to_plane(pts: np.ndarray, centroid: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """평면에 직교 투영 (NaN 행은 그대로 NaN)."""
    d = (pts - centroid) @ normal
    return pts - d[:, None] * normal[None, :]


def model_M(A: np.ndarray, mode: str) -> np.ndarray:
    """B_i = X⁻¹·M_i·Y 의 M_i. eye_to_hand: A_i, eye_in_hand: A_i⁻¹."""
    if mode == "eye_to_hand":
        return A
    if mode == "eye_in_hand":
        return inv_T(A)
    raise ValueError(f"알 수 없는 모드: {mode}")


# ============================================================
# 데이터 로드 + 사전 품질 필터 (3단계)
# ============================================================


@dataclass
class PoseObs:
    """포즈 하나의 관측."""

    name: str  # "pose_007"
    number: int  # 7
    A: np.ndarray  # base←TCP 4×4
    u: np.ndarray  # (K,2) subpixel 코너
    B_pnp: np.ndarray  # cam←board (solvePnP)
    pnp_rms: float  # PnP 재투영 RMS (px)
    q_raw: Optional[np.ndarray] = None  # (K,3) bilinear 보간 원본 (NaN = 결측)
    q: Optional[np.ndarray] = None  # (K,3) depth 소스가 쓰는 점 (depth_plane 이면 평면 투영본)
    B_depth: Optional[np.ndarray] = None  # cam←board (Kabsch)
    depth_rmse: Optional[float] = None
    nan_ratio: Optional[float] = None
    plane: Optional[Dict] = None  # {"inlier_ratio", "rms"}


@dataclass
class SessionData:
    poses: List[PoseObs]  # 필터 통과 (테스트셋 포함)
    excluded: List[Dict]  # [{"pose": name, "reason": str}]
    K: np.ndarray
    dist: np.ndarray
    objp: np.ndarray
    image_size: Tuple[int, int]
    has_depth: bool


def detect_corners(gray: np.ndarray, board_size: Tuple[int, int]) -> Optional[np.ndarray]:
    """legacy 와 같은 플래그로 검출 + cornerSubPix. 실패/부분 검출이면 None."""
    found, corners = cv2.findChessboardCorners(gray, board_size, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found or corners is None or len(corners) != board_size[0] * board_size[1]:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(np.float64)


def solve_pnp(objp: np.ndarray, u: np.ndarray, K: np.ndarray, dist: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """solvePnP(ITERATIVE, legacy 와 동일) → (cam←board, 재투영 RMS px)."""
    ok, rvec, tvec = cv2.solvePnP(objp, u.reshape(-1, 1, 2), K, dist)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    B = make_T(R, tvec)
    P = objp @ R.T + tvec.ravel()
    e = np.linalg.norm(project_points(P, K, dist) - u, axis=1)
    return B, float(np.sqrt(np.mean(e**2)))


def depth_observation(xyz: np.ndarray, u: np.ndarray, objp: np.ndarray, cfg: HandEyeConfig, rng: np.random.Generator) -> Dict:
    """point cloud 에서 코너 3D 점과 B_depth. {"q_raw","q","nan_ratio","B","rmse","plane"} ("B" 는 실패 시 None)."""
    q_raw = bilinear_xyz(xyz, u)
    valid = ~np.isnan(q_raw).any(axis=1)
    out = {"q_raw": q_raw, "q": q_raw.copy(), "nan_ratio": float(1.0 - valid.mean()), "B": None, "rmse": None, "plane": None}
    if cfg.depth_plane:
        plane = fit_plane_ransac(board_region_points(xyz, u), cfg.plane_ransac_thresh_mm, rng, cfg.plane_ransac_iters)
        if plane is not None:
            out["q"] = project_to_plane(q_raw, plane["centroid"], plane["normal"])
            out["plane"] = {"inlier_ratio": plane["inlier_ratio"], "rms": plane["rms"]}
    if valid.sum() >= cfg.min_depth_corners:
        out["B"], out["rmse"] = kabsch(objp[valid], out["q"][valid])
    return out


def load_session(session_dir: str, cfg: HandEyeConfig, need_depth: Optional[bool] = None) -> SessionData:
    """세션 폴더 → 필터를 통과한 포즈 관측.

    제외 기준(모두 hand-eye 결과와 무관하고, **모든 소스에 공통** — 같은 이미지 집합으로 비교하려고):
      1) 파일 누락  2) 코너 검출 실패/부분 검출  3) solvePnP 실패
      4) (depth 사용 시) point cloud 없음 / 코너 결측 비율 > max_nan_ratio / 유효 코너 부족
      5) PnP 재투영 RMS > pnp_rms_factor × 중앙값 (중앙값은 PnP 가 성공한 이미지 전체 기준)
    """
    sp = Path(session_dir)
    if need_depth is None:
        need_depth = any(s in DEPTH_SOURCES for s in cfg.sources)
    intr = json.loads((sp / "intrinsics.json").read_text())
    K = np.array(intr["camera_matrix"], dtype=np.float64)
    dist = np.array(intr["dist_coeffs"], dtype=np.float64).ravel()
    objp = board_points(cfg.board_size, cfg.square_size)
    rng = np.random.default_rng(cfg.seed)

    cands: List[PoseObs] = []
    excluded: List[Dict] = []
    image_size = (0, 0)
    for pd in sorted(sp.glob("pose_*")):
        name = pd.name
        try:
            number = int(name.split("_")[1])
        except (IndexError, ValueError):
            continue
        tcp_f, img_f, xyz_f = pd / "tcp.json", pd / "image.png", pd / "pointcloud_xyz.npy"
        if not tcp_f.exists() or not img_f.exists():
            excluded.append({"pose": name, "reason": "파일 누락 (tcp.json / image.png)"})
            continue
        A = tcp_to_homogeneous(json.loads(tcp_f.read_text()))
        img = cv2.imread(str(img_f))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        u = detect_corners(gray, cfg.board_size)
        if u is None:
            excluded.append({"pose": name, "reason": "코너 검출 실패 또는 부분 검출"})
            continue
        pnp = solve_pnp(objp, u, K, dist)
        if pnp is None:
            excluded.append({"pose": name, "reason": "solvePnP 실패"})
            continue
        obs = PoseObs(name=name, number=number, A=A, u=u, B_pnp=pnp[0], pnp_rms=pnp[1])
        if need_depth:
            if not xyz_f.exists():
                excluded.append({"pose": name, "reason": "point cloud(pointcloud_xyz.npy) 없음"})
                continue
            d = depth_observation(np.load(str(xyz_f)), u, objp, cfg, rng)
            obs.q_raw, obs.q, obs.nan_ratio, obs.plane = d["q_raw"], d["q"], d["nan_ratio"], d["plane"]
            if d["nan_ratio"] > cfg.max_nan_ratio:
                excluded.append({"pose": name, "reason": f"point cloud 코너 결측 {d['nan_ratio'] * 100:.0f}% > {cfg.max_nan_ratio * 100:.0f}%"})
                continue
            if d["B"] is None:
                excluded.append({"pose": name, "reason": f"유효 depth 코너 < {cfg.min_depth_corners}"})
                continue
            obs.B_depth, obs.depth_rmse = d["B"], d["rmse"]
        cands.append(obs)

    # PnP 재투영 RMS 필터 — 중앙값은 PnP 가 성공한 모든 이미지 기준
    # (depth 필터로 빠진 이미지도 PnP RMS 는 있으므로 다시 계산하지 않고 후보만으로 구한다)
    poses: List[PoseObs] = []
    if cands:
        med = float(np.median([p.pnp_rms for p in cands]))
        for p in cands:
            if p.pnp_rms > cfg.pnp_rms_factor * med:
                excluded.append({"pose": p.name, "reason": f"PnP 재투영 RMS {p.pnp_rms:.3f}px > {cfg.pnp_rms_factor:g}×중앙값 {med:.3f}px"})
            else:
                poses.append(p)
    excluded.sort(key=lambda e: e["pose"])
    for e in excluded:
        logger.info(f"제외: {e['pose']} — {e['reason']}")
    return SessionData(poses=poses, excluded=excluded, K=K, dist=dist, objp=objp, image_size=image_size, has_depth=need_depth)


# ============================================================
# 정밀화 문제 (2·5단계)
# ============================================================


def _rv(R: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return R @ Rotation.from_rotvec(delta).as_matrix()


class Problem:
    """한 소스의 X·Y 공동 정밀화 문제.

    파라미터 12개 = [δX(3), tX(3), δY(3), tY(3)]. 회전은 초기 회전 R0 기준 **국소 회전벡터**
    (R = R0·exp(δ)) 로 둔다. 이 데이터의 X 는 회전각이 ~180° 라서(카메라가 아래를 봄), 전역
    회전벡터로 두면 |rvec|=π 근처의 특이점(표현이 뒤집힘)을 지나게 된다 — 국소 표현은 항상
    0 근처라 그 문제가 없다. 자유도는 같다(회전 3 + 이동 3, 각각).
    """

    def __init__(
        self,
        poses: Sequence[PoseObs],
        source: str,
        mode: str,
        objp: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
        sigma_px: Optional[float] = None,
        sigma_mm: Optional[float] = None,
    ):
        if source not in SOURCES:
            raise ValueError(f"알 수 없는 소스: {source}")
        self.source, self.mode = source, mode
        self.objp, self.K, self.dist = objp, K, dist
        self.M = np.stack([model_M(p.A, mode) for p in poses])
        self.u = np.stack([p.u for p in poses])
        self.use2d = source in ("pnp", "hybrid")
        self.use3d = source in DEPTH_SOURCES
        if self.use3d:
            self.q = np.stack([p.q for p in poses])
            self.valid = ~np.isnan(self.q).any(axis=-1)
        if source == "hybrid":
            if not sigma_px or not sigma_mm:
                raise ValueError("hybrid 는 sigma_px, sigma_mm 이 필요하다")
        self.sigma_px, self.sigma_mm = sigma_px, sigma_mm
        self.R0X = self.R0Y = None

    def predict(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """P_ik = X⁻¹·M_i·Y·p_k (N,K,3)."""
        T = inv_T(X) @ self.M @ Y
        return np.einsum("nij,kj->nki", T[:, :3, :3], self.objp) + T[:, None, :3, 3]

    def raw_residuals(self, X: np.ndarray, Y: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        P = self.predict(X, Y)
        r2 = (project_points(P, self.K, self.dist) - self.u).ravel() if self.use2d else None
        r3 = (self.q - P)[self.valid].ravel() if self.use3d else None
        return r2, r3

    def unpack(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return make_T(_rv(self.R0X, x[0:3]), x[3:6]), make_T(_rv(self.R0Y, x[6:9]), x[9:12])

    def residuals(self, x: np.ndarray) -> np.ndarray:
        X, Y = self.unpack(x)
        r2, r3 = self.raw_residuals(X, Y)
        if self.source == "pnp":
            return r2
        if self.source == "depth":
            return r3
        return np.concatenate([r2 / self.sigma_px, r3 / self.sigma_mm])

    def f_scale(self, cfg: HandEyeConfig) -> float:
        return {"pnp": cfg.f_scale_px, "depth": cfg.f_scale_mm, "hybrid": cfg.f_scale_hybrid}[self.source]

    def refine(self, X0: np.ndarray, Y0: np.ndarray, f_scale: float) -> Dict:
        """least_squares(trf, huber) — K·dist 고정."""
        self.R0X, self.R0Y = X0[:3, :3].copy(), Y0[:3, :3].copy()
        x0 = np.concatenate([np.zeros(3), X0[:3, 3], np.zeros(3), Y0[:3, 3]])
        res = least_squares(
            self.residuals, x0, method="trf", loss="huber", f_scale=f_scale, x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000
        )
        X, Y = self.unpack(res.x)
        return {"X": X, "Y": Y, "cost": float(res.cost), "nfev": int(res.nfev), "success": bool(res.success)}


def initial_candidates(poses: Sequence[PoseObs], source: str, mode: str) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """4단계: calibrateHandEye 5종 → X 초기값, 각 X 마다 Y = chordal mean(M_i⁻¹·X·B_i).

    B_i 는 소스의 관측: pnp → solvePnP, depth → Kabsch, hybrid → solvePnP (모든 이미지에 있음).
    calibrateHandEye 의 "gripper2base" 입력은 M_i⁻¹ (eye_to_hand 면 base→gripper 역행렬 = legacy 와 동일).
    """
    Bs = [p.B_depth if source == "depth" else p.B_pnp for p in poses]
    Ms = [model_M(p.A, mode) for p in poses]
    Minv = [inv_T(M) for M in Ms]
    R_g = [m[:3, :3] for m in Minv]
    t_g = [m[:3, 3].reshape(3, 1) for m in Minv]
    R_t = [B[:3, :3] for B in Bs]
    t_t = [B[:3, 3].reshape(3, 1) for B in Bs]
    out = []
    for name, flag in SOLVERS.items():
        try:
            R, t = cv2.calibrateHandEye(R_g, t_g, R_t, t_t, method=flag)
            if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
                raise ValueError("솔버 출력에 NaN")
            if np.linalg.det(R) < 0 or not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
                logger.info(f"  [{name}] 출력 회전이 직교/양의 행렬식이 아님 (det={np.linalg.det(R):.3f}) → 가장 가까운 회전으로 보정")
            X0 = make_T(nearest_rotation(R), t)
            if not np.all(np.isfinite(X0)):
                raise ValueError("NaN")
            Y0 = mean_transform([mi @ X0 @ B for mi, B in zip(Minv, Bs)])
            out.append((name, X0, Y0))
        except Exception as e:  # 솔버 하나가 실패해도 나머지로 진행
            logger.warning(f"  [{name}] 초기값 실패: {e}")
    return out


@dataclass
class Fit:
    source: str
    X: np.ndarray
    Y: np.ndarray
    cost: float
    solver: str
    starts: List[Dict] = field(default_factory=list)  # [{"solver","cost","X"}]
    max_dt_mm: float = 0.0
    max_dr_deg: float = 0.0
    converged: bool = True


@_single_thread
def fit_source(
    poses: Sequence[PoseObs],
    source: str,
    cfg: HandEyeConfig,
    K: np.ndarray,
    dist: np.ndarray,
    objp: np.ndarray,
    sigma: Tuple[Optional[float], Optional[float]] = (None, None),
    single_start: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[Fit]:
    """4~5단계: 5개 초기값(multi-start) 정밀화 → cost 최소 해. single_start 면 그 값 하나만."""
    prob = Problem(poses, source, cfg.mode, objp, K, dist, *sigma)
    fs = prob.f_scale(cfg)
    if single_start is not None:
        r = prob.refine(single_start[0], single_start[1], fs)
        return Fit(source, r["X"], r["Y"], r["cost"], "single")
    starts = []
    for name, X0, Y0 in initial_candidates(poses, source, cfg.mode):
        try:
            r = prob.refine(X0, Y0, fs)
            starts.append({"solver": name, "cost": r["cost"], "X": r["X"], "Y": r["Y"], "nfev": r["nfev"]})
        except Exception as e:
            logger.warning(f"  [{name}] 정밀화 실패: {e}")
    if not starts:
        return None
    best = min(starts, key=lambda s: s["cost"])
    dt = max(np.linalg.norm(a["X"][:3, 3] - b["X"][:3, 3]) for a in starts for b in starts)
    dr = max(rot_angle_deg(a["X"][:3, :3], b["X"][:3, :3]) for a in starts for b in starts)
    conv = dt <= cfg.conv_tol_mm and dr <= cfg.conv_tol_deg
    return Fit(source, best["X"], best["Y"], best["cost"], best["solver"], starts, float(dt), float(dr), bool(conv))


# ============================================================
# 평가 (6~8단계)
# ============================================================


def pose_errors(X: np.ndarray, Y: np.ndarray, pose: PoseObs, mode: str, objp, K, dist) -> Dict[str, np.ndarray]:
    """한 포즈의 코너별 오차. e2d(px), e3d/ez/exy(mm, q 없으면 NaN). Z = 카메라 광축."""
    T = inv_T(X) @ model_M(pose.A, mode) @ Y
    P = objp @ T[:3, :3].T + T[:3, 3]
    e2d = np.linalg.norm(project_points(P, K, dist) - pose.u, axis=1)
    if pose.q is not None:
        d = pose.q - P
        e3d = np.linalg.norm(d, axis=1)
        ez = np.abs(d[:, 2])
        exy = np.linalg.norm(d[:, :2], axis=1)
    else:
        e3d = ez = exy = np.full(len(objp), np.nan)
    return {"e2d": e2d, "e3d": e3d, "ez": ez, "exy": exy}


def err_stats(e: np.ndarray) -> Dict[str, float]:
    """RMS, 중앙값, 95백분위, 최대 (NaN 무시)."""
    e = np.asarray(e, dtype=np.float64).ravel()
    e = e[~np.isnan(e)]
    if e.size == 0:
        return {"rms": float("nan"), "median": float("nan"), "p95": float("nan"), "max": float("nan"), "n": 0}
    return {
        "rms": float(np.sqrt(np.mean(e**2))),
        "median": float(np.median(e)),
        "p95": float(np.percentile(e, 95)),
        "max": float(e.max()),
        "n": int(e.size),
    }


def _rms(e: np.ndarray) -> float:
    e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e**2))) if e.size else float("nan")


def pooled_stats(per_pose: Sequence[Dict[str, np.ndarray]]) -> Dict[str, Dict]:
    return {k: err_stats(np.concatenate([p[k] for p in per_pose])) for k in ("e2d", "e3d", "ez", "exy")}


def mad_flags(values: Sequence[float]) -> List[bool]:
    """중앙값 + 3·MAD 초과 여부 (표시만, 제거하지 않음). MAD = median(|x − median|)."""
    v = np.asarray(values, dtype=np.float64)
    ok = ~np.isnan(v)
    if ok.sum() < 3:
        return [False] * len(v)
    med = np.median(v[ok])
    mad = np.median(np.abs(v[ok] - med))
    return [bool(ok[i] and v[i] > med + 3 * mad) for i in range(len(v))]


@_single_thread
def leave_one_out(
    poses: Sequence[PoseObs], source: str, cfg: HandEyeConfig, K, dist, objp, sigma=(None, None), progress: Optional[Callable] = None
) -> List[Dict]:
    """6단계: 포즈 i 를 빼고 4~5단계 전체(5개 초기값 + 정밀화)를 다시 → 빠진 i 를 2D/3D 로 평가."""
    rows = []
    for i, p in enumerate(poses):
        if progress:
            progress(f"LOO [{source}] {i + 1}/{len(poses)} ({p.name})")
        rest = [q for j, q in enumerate(poses) if j != i]
        fit = fit_source(rest, source, cfg, K, dist, objp, sigma)
        if fit is None:
            rows.append({"pose": p.name, "failed": True})
            continue
        e = pose_errors(fit.X, fit.Y, p, cfg.mode, objp, K, dist)
        rows.append(
            {
                "pose": p.name,
                "errors": e,
                "e2d_rms": _rms(e["e2d"]),
                "e3d_rms": _rms(e["e3d"]),
                "ez_rms": _rms(e["ez"]),
                "exy_rms": _rms(e["exy"]),
                "n3d": int((~np.isnan(e["e3d"])).sum()),
                "solver": fit.solver,
                "converged": fit.converged,
            }
        )
    ok = [r for r in rows if not r.get("failed")]
    f2 = mad_flags([r["e2d_rms"] for r in ok])
    f3 = mad_flags([r["e3d_rms"] for r in ok])
    for r, a, b in zip(ok, f2, f3):
        r["flag_2d"], r["flag_3d"] = a, b
    return rows


@_single_thread
def opencv_baseline_loo(poses: Sequence[PoseObs], source: str, cfg: HandEyeConfig, K, dist, objp, progress: Optional[Callable] = None) -> Dict:
    """비교 기준선: OpenCV calibrateHandEye 5종을 **정밀화 없이** 그대로 쓴 결과를 v2 와 같은 LOO 로 평가.

    fold 마다 나머지 포즈로 initial_candidates(4단계)만 실행 — 솔버별 X 와, 예측에 필요한 Y
    (= chordal mean, 솔버는 Y 를 주지 않으므로)로 빠진 포즈를 2D/3D 평가한다. v2 가 이 값을
    초기값으로 받아 정밀화하므로, 둘의 차이가 곧 "정밀화(5~6단계)로 얻은 개선" 이다.
    source 는 보드 포즈 B_i 의 출처: pnp(solvePnP) 또는 depth(Kabsch). hybrid 는 B 가 pnp 와 같아 따로 없다.

    Returns: {"solvers": {이름: {"e2d": 통계, "e3d": 통계, "n_folds": int}}, "best_2d": 이름, "best_3d": 이름}
      best_* 는 결과를 보고 고른 최선(사후 선택) — 기준선을 유리하게 잡은 것이라 v2 와의 비교는 보수적이다.
    """
    per: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for i, p in enumerate(poses):
        if progress:
            progress(f"LOO [opencv/{source}] {i + 1}/{len(poses)} ({p.name})")
        rest = [q for j, q in enumerate(poses) if j != i]
        for name, X0, Y0 in initial_candidates(rest, source, cfg.mode):
            per.setdefault(name, []).append(pose_errors(X0, Y0, p, cfg.mode, objp, K, dist))
    solvers = {}
    for name in SOLVERS:  # 순서 고정
        if name in per:
            st = pooled_stats(per[name])
            solvers[name] = {"e2d": st["e2d"], "e3d": st["e3d"], "n_folds": len(per[name])}
    if not solvers:
        return {"solvers": {}, "best_2d": None, "best_3d": None}

    def _best(key):
        ok = {n: v[key]["rms"] for n, v in solvers.items() if not np.isnan(v[key]["rms"])}
        return min(ok, key=ok.get) if ok else None

    return {"solvers": solvers, "best_2d": _best("e2d"), "best_3d": _best("e3d")}


@_single_thread
def bootstrap(poses, source, cfg, K, dist, objp, final: Fit, sigma=(None, None), progress=None) -> Dict:
    """8단계: 포즈 복원추출 n회, 최종 해에서 단일 시작 정밀화 → X 불확도."""
    rng = np.random.default_rng(cfg.seed + 1)
    ts, angs = [], []
    N = len(poses)
    for b in range(cfg.bootstrap):
        if progress and b % 50 == 0:
            progress(f"bootstrap [{source}] {b}/{cfg.bootstrap}")
        idx = rng.integers(0, N, N)
        f = fit_source([poses[i] for i in idx], source, cfg, K, dist, objp, sigma, single_start=(final.X, final.Y))
        ts.append(f.X[:3, 3])
        angs.append(rot_angle_deg(final.X[:3, :3], f.X[:3, :3]))
    ts, angs = np.array(ts), np.array(angs)
    sd = ts.std(axis=0, ddof=1)
    return {
        "n": cfg.bootstrap,
        "t_sigma_mm": sd.tolist(),
        "t_sigma_norm_mm": float(np.sqrt(np.sum(sd**2))),
        "t_ci95_mm": [[float(np.percentile(ts[:, k], 2.5)), float(np.percentile(ts[:, k], 97.5))] for k in range(3)],
        "rot_sigma_deg": float(np.sqrt(np.mean(angs**2))),
        "rot_p95_deg": float(np.percentile(angs, 95)),
    }


@_single_thread
def learning_curve(poses, source, cfg, K, dist, objp, sigma=(None, None), progress=None) -> List[Dict]:
    """8단계(옵션): n 개 무작위로 fit → 나머지로 평가, lc_reps 회 반복."""
    rng = np.random.default_rng(cfg.seed + 2)
    N = len(poses)
    out = []
    for n in range(cfg.lc_min, N - 2, cfg.lc_step):
        e3, e2 = [], []
        for r in range(cfg.lc_reps):
            if progress:
                progress(f"learning curve [{source}] n={n} {r + 1}/{cfg.lc_reps}")
            idx = rng.permutation(N)
            tr, te = [poses[i] for i in idx[:n]], [poses[i] for i in idx[n:]]
            f = fit_source(tr, source, cfg, K, dist, objp, sigma)
            if f is None:
                continue
            errs = [pose_errors(f.X, f.Y, p, cfg.mode, objp, K, dist) for p in te]
            e3.append(_rms(np.concatenate([e["e3d"] for e in errs])))
            e2.append(_rms(np.concatenate([e["e2d"] for e in errs])))
        out.append(
            {
                "source": source,
                "n": n,
                "e3d_mean": float(np.nanmean(e3)) if e3 else float("nan"),
                "e3d_std": float(np.nanstd(e3)) if e3 else float("nan"),
                "e2d_mean": float(np.nanmean(e2)) if e2 else float("nan"),
                "e2d_std": float(np.nanstd(e2)) if e2 else float("nan"),
            }
        )
    return out


# ============================================================
# 진단 (9단계)
# ============================================================


def pose_diversity(poses: Sequence[PoseObs]) -> Dict:
    """로봇 포즈 쌍 간 상대 회전각 분포 + 회전축 다양성.

    hand-eye 는 포즈 '사이의 움직임'에서 X 를 푼다(AX=XB). 상대 회전이 작거나 회전축이 한
    방향으로 몰리면 X 의 일부 성분이 관측되지 않는다. 축 다양성은 상대 회전축 단위벡터들의
    산포 행렬 고유값(합 1)으로 본다 — 세 값이 고를수록(이상적 1/3씩) 좋다.
    """
    Rs = [p.A[:3, :3] for p in poses]
    angs, axes = [], []
    for i in range(len(Rs)):
        for j in range(i + 1, len(Rs)):
            rv = Rotation.from_matrix(Rs[i].T @ Rs[j]).as_rotvec()
            a = np.linalg.norm(rv)
            angs.append(np.degrees(a))
            if a > 1e-6:
                axes.append(rv / a)
    angs = np.array(angs)
    if len(axes):
        Ax = np.array(axes)
        ev = np.sort(np.linalg.eigvalsh(Ax.T @ Ax / len(Ax)))[::-1]
    else:
        ev = np.zeros(3)
    warn = []
    if len(poses) < 10:
        warn.append(f"포즈 수 {len(poses)} < 10")
    if angs.size and np.median(angs) < 30:
        warn.append(f"상대 회전각 중앙값 {np.median(angs):.1f}° < 30°")
    if ev[-1] < 0.05:
        warn.append(f"회전축이 한 평면/방향에 몰림 (최소 고유값 {ev[-1]:.3f} < 0.05)")
    return {
        "n_poses": len(poses),
        "rel_angle_deg": {
            "min": float(angs.min()) if angs.size else float("nan"),
            "median": float(np.median(angs)) if angs.size else float("nan"),
            "max": float(angs.max()) if angs.size else float("nan"),
        },
        "frac_pairs_below_30deg": float((angs < 30).mean()) if angs.size else float("nan"),
        "axis_eigenvalues": ev.tolist(),
        "warnings": warn,
    }


def pnp_vs_depth(poses: Sequence[PoseObs], objp: np.ndarray) -> Optional[Dict]:
    """이미지별 B_pnp 와 B_depth 차이 + ΔZ 를 거리 Z 에 대해 선형회귀.

    이동 차이는 **보드 중심**(코너 무게중심) 기준이다. 보드 원점은 보드 모서리의 코너라,
    회전이 조금만 달라도 지렛대 효과로 이동 차이가 부풀려지기 때문.
    """
    rows = []
    c = objp.mean(axis=0)
    for p in poses:
        if p.B_depth is None:
            continue
        cp = p.B_pnp[:3, :3] @ c + p.B_pnp[:3, 3]
        cd = p.B_depth[:3, :3] @ c + p.B_depth[:3, 3]
        rows.append({"pose": p.name, "d": cd - cp, "Z": float(cp[2]), "dr": rot_angle_deg(p.B_pnp[:3, :3], p.B_depth[:3, :3])})
    if len(rows) < 2:
        return None
    D = np.array([r["d"] for r in rows])
    Z = np.array([r["Z"] for r in rows])
    dr = np.array([r["dr"] for r in rows])
    slope, intercept = np.polyfit(Z, D[:, 2], 1)
    pred = slope * Z + intercept
    ss_res = float(np.sum((D[:, 2] - pred) ** 2))
    ss_tot = float(np.sum((D[:, 2] - D[:, 2].mean()) ** 2))
    return {
        "n": len(rows),
        "dt_mean_mm": D.mean(axis=0).tolist(),
        "dt_std_mm": D.std(axis=0, ddof=1).tolist(),
        "dr_mean_deg": float(dr.mean()),
        "dr_std_deg": float(dr.std(ddof=1)),
        "dz_vs_z": {
            "slope_pct": float(slope * 100.0),
            "intercept_mm": float(intercept),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "z_range_mm": [float(Z.min()), float(Z.max())],
        },
        "per_pose": [
            {"pose": r["pose"], "dx": float(r["d"][0]), "dy": float(r["d"][1]), "dz": float(r["d"][2]), "Z": r["Z"], "dr_deg": r["dr"]} for r in rows
        ],
    }


def depth_scale_check(poses: Sequence[PoseObs], board_size: Tuple[int, int], square_size: float, bin_mm: float = 100.0) -> Optional[Dict]:
    """point cloud 치수 정확도: 인접 코너 3D 거리 평균 / 공칭 칸 크기 − 1 (%).

    평면 투영 전 원본 q_raw 를 쓴다 (평면 투영은 면내 거리를 거의 안 바꾸지만, 카메라 자체의
    스케일을 보려는 목적이라 가공 전 값이 맞다). 거리 구간은 보드 중심 Z 기준 bin_mm 간격.

    ⚠ 인접 코너 지표(scale_error_pct)는 깊이 노이즈가 있으면 **위로 치우친다**: 두 코너의
    노이즈 차이 δ 가 거리를 √(L² + δ²) ≈ L + δ²/(2L) 로 늘리므로, 기대 치우침 ≈ E[δ²]/(2L²).
    L=25mm, 코너 노이즈 σ=1.6mm 면 E[δ²]=2σ² → +0.41%. 그래서 같은 행/열의 **양 끝 코너**
    거리(L = (w−1)·칸, (h−1)·칸)로 잰 span_scale_error_pct 도 함께 낸다 — 같은 노이즈에서
    치우침이 (25/L)² 배로 줄어든다(8×6 보드: 1/49, 1/25). 실제 스케일은 이쪽을 본다.
    """
    w, h = board_size
    per = []
    for p in poses:
        if p.q_raw is None:
            continue
        g = p.q_raw.reshape(h, w, 3)
        d = np.concatenate([np.linalg.norm(g[:, 1:] - g[:, :-1], axis=-1).ravel(), np.linalg.norm(g[1:] - g[:-1], axis=-1).ravel()])
        d = d[~np.isnan(d)]
        # 양 끝 코너: 행마다 (w−1)칸, 열마다 (h−1)칸
        span = np.concatenate(
            [np.linalg.norm(g[:, -1] - g[:, 0], axis=-1) / ((w - 1) * square_size), np.linalg.norm(g[-1] - g[0], axis=-1) / ((h - 1) * square_size)]
        )
        span = span[~np.isnan(span)]
        if d.size == 0:
            continue
        per.append(
            {
                "pose": p.name,
                "Z": float(np.nanmean(p.q_raw[:, 2])),
                "mean_mm": float(d.mean()),
                "n": int(d.size),
                "span_ratio": float(span.mean()) if span.size else float("nan"),
                "n_span": int(span.size),
            }
        )
    if not per:
        return None

    def pct(rows):
        allm = np.average([r["mean_mm"] for r in rows], weights=[r["n"] for r in rows])
        return float((allm / square_size - 1.0) * 100.0)

    def span_pct(rows):
        rs = [r for r in rows if r["n_span"] > 0]
        if not rs:
            return float("nan")
        return float((np.average([r["span_ratio"] for r in rs], weights=[r["n_span"] for r in rs]) - 1.0) * 100.0)

    zs = np.array([r["Z"] for r in per])
    bins = []
    lo = math.floor(zs.min() / bin_mm) * bin_mm
    while lo <= zs.max():
        sel = [r for r in per if lo <= r["Z"] < lo + bin_mm]
        if sel:
            bins.append({"z_from": lo, "z_to": lo + bin_mm, "n_images": len(sel), "scale_error_pct": pct(sel), "span_scale_error_pct": span_pct(sel)})
        lo += bin_mm
    return {"scale_error_pct": pct(per), "span_scale_error_pct": span_pct(per), "by_distance": bins, "per_pose": per}


def intrinsics_vs_pointcloud(poses: Sequence[PoseObs], K, dist) -> Optional[Dict]:
    """point cloud 코너 점을 K·dist 로 투영했을 때 원래 코너 픽셀에서 벗어난 거리(px).

    같은 카메라라면 0 이어야 한다(XYZ 가 그 픽셀에서 샘플링됐으므로). 0 이 아니면 2D 모델
    (K, dist)과 point cloud 사이에 계통 차이가 있다는 뜻 — 10단계 판정 해석에 필요하다.
    """
    es = []
    for p in poses:
        if p.q_raw is None:
            continue
        ok = ~np.isnan(p.q_raw).any(axis=1)
        if ok.any():
            es.append(np.linalg.norm(project_points(p.q_raw[ok], K, dist) - p.u[ok], axis=1))
    if not es:
        return None
    return err_stats(np.concatenate(es))


def legacy_consistency(X: np.ndarray, poses: Sequence[PoseObs], mode: str, use: str) -> Optional[float]:
    """기존 자기 일관성 지표(mm) — calibration._evaluate_hand_eye 그대로. use = "pnp" | "depth" 관측 B."""
    Bs = [p.B_pnp if use == "pnp" else p.B_depth for p in poses]
    if any(B is None for B in Bs):
        return None
    Minv = [inv_T(model_M(p.A, mode)) for p in poses]
    m, _ = _evaluate_hand_eye(
        X, [m[:3, :3] for m in Minv], [m[:3, 3].reshape(3, 1) for m in Minv], [B[:3, :3] for B in Bs], [B[:3, 3].reshape(3, 1) for B in Bs], mode
    )
    return float(m)


def estimate_sigmas(fits: Dict[str, Fit], poses, cfg, K, dist, objp) -> Tuple[float, float]:
    """hybrid 정규화 σ: 단일 소스 정밀화 잔차의 **성분별** RMS (2D: du,dv / 3D: dx,dy,dz)."""
    sp = cfg.sigma_px
    sm = cfg.sigma_mm
    if sp is None:
        pr = Problem(poses, "pnp", cfg.mode, objp, K, dist)
        r2, _ = pr.raw_residuals(fits["pnp"].X, fits["pnp"].Y)
        sp = float(np.sqrt(np.mean(r2**2)))
    if sm is None:
        pr = Problem(poses, "depth", cfg.mode, objp, K, dist)
        _, r3 = pr.raw_residuals(fits["depth"].X, fits["depth"].Y)
        sm = float(np.sqrt(np.mean(r3**2)))
    return sp, sm


# ============================================================
# 비교와 판정 (10단계)
# ============================================================


def verdict(cross: Dict[str, Dict]) -> Dict:
    """교차 평가 표(LOO RMS) → 판정.

    - 한 소스가 2D·3D 지표 모두 최소 → 추천
    - pnp 가 2D 에서만, depth 가 3D 에서만 이기면 → 계통 오차, 물리 검증 필요
    - 그 밖(hybrid 가 한쪽만 이기는 등) → 명확한 우위 없음, 물리 검증 권장
    """
    srcs = [s for s in cross if not math.isnan(cross[s]["e2d"]["rms"]) and not math.isnan(cross[s]["e3d"]["rms"])]
    if not srcs:
        return {"recommend": None, "text": "비교할 소스가 없다"}
    b2 = min(srcs, key=lambda s: cross[s]["e2d"]["rms"])
    b3 = min(srcs, key=lambda s: cross[s]["e3d"]["rms"])
    if b2 == b3:
        return {"recommend": b2, "best_2d": b2, "best_3d": b3, "text": f"'{b2}' 가 2D·3D 지표 모두에서 가장 좋다 → '{b2}' 추천"}
    if b2 == "pnp" and b3 == "depth":
        return {
            "recommend": None,
            "best_2d": b2,
            "best_3d": b3,
            "text": "2D 모델과 depth 사이에 계통 오차가 있어 보드 데이터만으로는 판정할 수 없고, 물리 검증이 필요하다 "
            "(pnp 는 2D 지표에서만, depth 는 3D 지표에서만 이긴다)",
        }
    return {
        "recommend": None,
        "best_2d": b2,
        "best_3d": b3,
        "text": f"명확한 우위 없음 — 2D 최선 '{b2}', 3D 최선 '{b3}'. 보드 데이터만으로는 판정할 수 없어 물리 검증을 권장한다",
    }


def loo_sanity(loo: Optional[Dict], cfg: HandEyeConfig) -> List[str]:
    """LOO 통계가 상식선(cfg.sane_loo_mm / sane_loo_px)을 넘는 항목을 문장으로. 빈 목록 = 정상.

    NaN(예: depth 가 없는 세션의 3D) 은 판단하지 않는다."""
    if not loo:
        return []
    out = []
    e3, e2 = loo["e3d"]["rms"], loo["e2d"]["rms"]
    if not math.isnan(e3) and e3 > cfg.sane_loo_mm:
        out.append(f"LOO 3D RMS {e3:.2f} mm > {cfg.sane_loo_mm:g} mm")
    if not math.isnan(e2) and e2 > cfg.sane_loo_px:
        out.append(f"LOO 2D RMS {e2:.2f} px > {cfg.sane_loo_px:g} px")
    return out


def mode_hint(cfg: HandEyeConfig) -> str:
    other = "eye_in_hand" if cfg.mode == "eye_to_hand" else "eye_to_hand"
    return (
        f"모드(지금 {cfg.mode})가 실제 설치와 맞는지 먼저 확인할 것 — `--mode {other}` 로 다시 실행해 비교. "
        "모드가 맞다면 보드 크기(--board/--square)와 포즈 파일(tcp.json)을 확인"
    )


def check_mode_suspect(J: Dict, cfg: HandEyeConfig) -> None:
    """모든 소스의 LOO 가 상식선을 넘으면 판정을 '입력 확인'으로 바꾼다 (J 를 제자리 수정).

    한 소스만 나쁘면 그 소스 문제일 수 있지만, 셋 다 수십 mm 면 소스와 무관한 입력(대개 모드)이 틀린 것이다.
    모드가 틀려도 hybrid 처럼 multi-start 는 '수렴'으로 나올 수 있어 수렴 여부만으로는 못 잡는다."""
    if "verdict" not in J:
        return
    bad = {s: loo_sanity(r.get("loo"), cfg) for s, r in J["sources"].items() if r.get("loo")}
    if not bad or not all(bad.values()):
        return
    v = J["verdict"]
    v["recommend"] = None
    v["mode_suspect"] = True
    v["text"] = f"⚠ 모든 소스의 LOO 오차가 상식선을 넘는다 (정상 데이터는 수 mm 이내) → 결과를 쓰지 말 것. {mode_hint(cfg)}. (원래 판정: {v['text']})"


def save_blockers(J: Dict, source: str, cfg: HandEyeConfig) -> List[str]:
    """source 의 결과를 calibration_result.json 에 저장하면 안 되는 이유들. 빈 목록 = 저장해도 됨.

    저장된 X 는 모든 탭이 로봇 목표 계산에 바로 쓰므로, 틀린 입력으로 나온 결과가 '✅ 저장' 으로 끝나면 안 된다."""
    r = J["sources"][source]
    out = []
    ms = r["multistart"]
    if not ms["converged"]:
        out.append(f"multi-start 미수렴 (초기값에 따라 X 가 {ms['max_dt_mm']:.1f} mm / {ms['max_dr_deg']:.2f}° 달라짐)")
    if not r.get("loo"):
        out.append("LOO 를 돌리지 않아 결과를 검증할 수 없음 (--no-loo)")
    else:
        out += loo_sanity(r["loo"], cfg)
    return out


# ============================================================
# 전체 실행
# ============================================================


def _T_summary(T: np.ndarray) -> Dict:
    tcp = homogeneous_to_tcp(T)
    return {"matrix": T.tolist(), "t_mm": T[:3, 3].tolist(), "abc_deg": [tcp["a"], tcp["b"], tcp["c"]]}


@_single_thread
def run(session_dir: str, cfg: HandEyeConfig, progress: Optional[Callable[[str], None]] = None) -> Dict:
    """2~10단계 전체. 결과 dict (JSON 직렬화 가능한 부분은 'json', 행렬 등 원본은 'fits' 등)."""
    say = progress or (lambda m: logger.info(m))
    data = load_session(session_dir, cfg)
    K, dist, objp = data.K, data.dist, data.objp
    test_set = set(cfg.test_poses)
    train = [p for p in data.poses if p.number not in test_set]
    test = [p for p in data.poses if p.number in test_set]
    missing_test = sorted(test_set - {p.number for p in data.poses})
    say(f"포즈: 학습 {len(train)} / 테스트 {len(test)} / 제외 {len(data.excluded)}")
    if len(train) < 3:
        raise RuntimeError(f"학습 포즈가 3개 미만 ({len(train)})")

    order = [s for s in ("pnp", "depth", "hybrid") if s in cfg.sources]
    if "hybrid" in order and (cfg.sigma_px is None or cfg.sigma_mm is None):
        # σ 추정에 단일 소스 해가 필요 — 요청에 없어도 먼저 푼다 (결과에는 안 넣음)
        for s in ("pnp", "depth"):
            if s not in order:
                order.insert(0, s)
    fits: Dict[str, Fit] = {}
    sigma = (cfg.sigma_px, cfg.sigma_mm)
    for s in order:
        if s == "hybrid":
            sigma = estimate_sigmas(fits, train, cfg, K, dist, objp)
            say(f"hybrid σ: {sigma[0]:.4f} px, {sigma[1]:.4f} mm")
        say(f"정밀화 [{s}] (5개 초기값)")
        f = fit_source(train, s, cfg, K, dist, objp, sigma if s == "hybrid" else (None, None))
        if f is None:
            raise RuntimeError(f"[{s}] 모든 초기값이 실패")
        fits[s] = f
        if not f.converged:
            logger.warning(f"[{s}] multi-start 수렴 안 함: X 이동 차이 {f.max_dt_mm:.4f} mm, 회전 차이 {f.max_dr_deg:.5f}°")
    sources = [s for s in ("pnp", "depth", "hybrid") if s in cfg.sources]

    out: Dict = {
        "config": cfg.to_dict(),
        "session": str(session_dir),
        "n_train": len(train),
        "n_test": len(test),
        "train_poses": [p.name for p in train],
        "test_poses": [p.name for p in test],
        "test_poses_missing": [f"pose_{n:03d}" for n in missing_test],
        "excluded": data.excluded,
        "hybrid_sigma": {"px": sigma[0], "mm": sigma[1]} if "hybrid" in sources else None,
        "sources": {},
    }
    per_pose_rows: List[Dict] = []
    cross: Dict[str, Dict] = {}
    lc_rows: List[Dict] = []
    for s in sources:
        f = fits[s]
        sg = sigma if s == "hybrid" else (None, None)
        ins = pooled_stats([pose_errors(f.X, f.Y, p, cfg.mode, objp, K, dist) for p in train])
        so = {
            "X": _T_summary(f.X),
            "Y": _T_summary(f.Y),
            "init_solver": f.solver,
            "cost": f.cost,
            "multistart": {
                "converged": f.converged,
                "max_dt_mm": f.max_dt_mm,
                "max_dr_deg": f.max_dr_deg,
                "starts": [{"solver": st["solver"], "cost": st["cost"], "nfev": st["nfev"]} for st in f.starts],
            },
            "in_sample": {
                "e2d": ins["e2d"],
                "e3d": ins["e3d"],
                "legacy_consistency_mm_pnpB": legacy_consistency(f.X, train, cfg.mode, "pnp"),
                "legacy_consistency_mm_depthB": legacy_consistency(f.X, train, cfg.mode, "depth") if data.has_depth else None,
            },
        }
        if cfg.loo:
            rows = leave_one_out(train, s, cfg, K, dist, objp, sg, say)
            ok = [r for r in rows if not r.get("failed")]
            st = pooled_stats([r["errors"] for r in ok])
            so["loo"] = {k: st[k] for k in ("e2d", "e3d", "ez", "exy")}
            so["loo"]["failed"] = [r["pose"] for r in rows if r.get("failed")]
            so["loo"]["flagged_2d"] = [r["pose"] for r in ok if r.get("flag_2d")]
            so["loo"]["flagged_3d"] = [r["pose"] for r in ok if r.get("flag_3d")]
            so["loo"]["unconverged_folds"] = [r["pose"] for r in ok if not r["converged"]]
            cross[s] = {"e2d": st["e2d"], "e3d": st["e3d"]}
            for r in rows:
                if r.get("failed"):
                    per_pose_rows.append({"source": s, "pose": r["pose"], "failed": True})
                else:
                    per_pose_rows.append(
                        {
                            "source": s,
                            "pose": r["pose"],
                            "e2d_rms_px": r["e2d_rms"],
                            "e3d_rms_mm": r["e3d_rms"],
                            "ez_rms_mm": r["ez_rms"],
                            "exy_rms_mm": r["exy_rms"],
                            "n_corners_3d": r["n3d"],
                            "flag_2d": r["flag_2d"],
                            "flag_3d": r["flag_3d"],
                            "fold_solver": r["solver"],
                        }
                    )
        if test:
            te = pooled_stats([pose_errors(f.X, f.Y, p, cfg.mode, objp, K, dist) for p in test])
            so["test"] = {k: te[k] for k in ("e2d", "e3d", "ez", "exy")}
        if cfg.bootstrap > 0:
            so["bootstrap"] = bootstrap(train, s, cfg, K, dist, objp, f, sg, say)
        if cfg.learning_curve:
            lc_rows += learning_curve(train, s, cfg, K, dist, objp, sg, say)
        out["sources"][s] = so

    if cfg.opencv_baseline:
        out["opencv_baseline"] = {}
        for s in ("pnp", "depth"):
            if s == "depth" and not data.has_depth:
                continue
            say(f"OpenCV 기준선 [{s}] (calibrateHandEye 5종, 정밀화 없음)")
            out["opencv_baseline"][s] = opencv_baseline_loo(train, s, cfg, K, dist, objp, say)

    diag = {"pose_diversity": pose_diversity(train)}
    if data.has_depth:
        diag["pnp_vs_depth"] = pnp_vs_depth(train, objp)
        diag["depth_scale"] = depth_scale_check(train, cfg.board_size, cfg.square_size)
        diag["intrinsics_vs_pointcloud_px"] = intrinsics_vs_pointcloud(train, K, dist)
        if cfg.depth_plane:
            pl = [p.plane for p in train if p.plane]
            diag["depth_plane"] = {
                "n_fitted": len(pl),
                "inlier_ratio_mean": float(np.mean([x["inlier_ratio"] for x in pl])) if pl else None,
                "rms_mean_mm": float(np.mean([x["rms"] for x in pl])) if pl else None,
            }
    out["diagnostics"] = diag
    if cross:
        out["cross_eval"] = cross
        out["verdict"] = verdict(cross) if len(cross) > 1 else {"recommend": list(cross)[0], "text": "소스가 하나뿐 — 비교 없음"}
        check_mode_suspect(out, cfg)
    return {"json": out, "fits": fits, "per_pose_rows": per_pose_rows, "learning_curve": lc_rows, "data": data}


# ============================================================
# 출력 (11단계)
# ============================================================


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_outputs(res: Dict, out_dir: str, extra_md: str = "") -> Dict[str, str]:
    """result.json, loo_per_pose.csv, cross_eval.csv, report.md, (옵션) learning_curve.csv/png."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    J = res["json"]
    paths = {}
    p = od / "result.json"
    p.write_text(json.dumps(J, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    paths["result"] = str(p)

    if res["per_pose_rows"]:
        p = od / "loo_per_pose.csv"
        keys = [
            "source",
            "pose",
            "e2d_rms_px",
            "e3d_rms_mm",
            "ez_rms_mm",
            "exy_rms_mm",
            "n_corners_3d",
            "flag_2d",
            "flag_3d",
            "fold_solver",
            "failed",
        ]
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in res["per_pose_rows"]:
                w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
        paths["loo_per_pose"] = str(p)

    if J.get("cross_eval"):
        p = od / "cross_eval.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["train_source", "loo_2d_rms_px", "loo_2d_p95_px", "loo_3d_rms_mm", "loo_3d_p95_mm"])
            for s, c in J["cross_eval"].items():
                w.writerow([s, f"{c['e2d']['rms']:.4f}", f"{c['e2d']['p95']:.4f}", f"{c['e3d']['rms']:.4f}", f"{c['e3d']['p95']:.4f}"])
        paths["cross_eval"] = str(p)

    if J.get("opencv_baseline"):
        p = od / "opencv_baseline.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["board_pose_source", "solver", "loo_2d_rms_px", "loo_3d_rms_mm", "n_folds"])
            for s, b in J["opencv_baseline"].items():
                for name, v in b["solvers"].items():
                    w.writerow([s, name, f"{v['e2d']['rms']:.4f}", f"{v['e3d']['rms']:.4f}", v["n_folds"]])
        paths["opencv_baseline"] = str(p)

    if res["learning_curve"]:
        p = od / "learning_curve.csv"
        keys = ["source", "n", "e3d_mean", "e3d_std", "e2d_mean", "e2d_std"]
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in res["learning_curve"]:
                w.writerow(r)
        paths["learning_curve_csv"] = str(p)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            for s in sorted({r["source"] for r in res["learning_curve"]}):
                rs = [r for r in res["learning_curve"] if r["source"] == s]
                n = [r["n"] for r in rs]
                for ax, key, unit in ((axs[0], "e3d", "mm"), (axs[1], "e2d", "px")):
                    ax.errorbar(n, [r[f"{key}_mean"] for r in rs], yerr=[r[f"{key}_std"] for r in rs], marker="o", capsize=3, label=s)
                    ax.set_xlabel("n poses (fit)")
                    ax.set_ylabel(f"held-out {key[1:].upper()} RMS ({unit})")
            for ax in axs:
                ax.grid(alpha=0.3)
                ax.legend()
            fig.tight_layout()
            p = od / "learning_curve.png"
            fig.savefig(p, dpi=120)
            plt.close(fig)
            paths["learning_curve_png"] = str(p)
        except Exception as e:  # 그림 실패는 결과에 영향 없음
            logger.warning(f"learning curve 그림 저장 실패: {e}")

    p = od / "report.md"
    p.write_text(render_report(J) + extra_md, encoding="utf-8")
    paths["report"] = str(p)
    return paths


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _pct(new: float, base: float) -> str:
    if base is None or new is None or np.isnan(base) or np.isnan(new) or base == 0:
        return "-"
    return f"{(new - base) / base * 100:+.0f}%"


def opencv_baseline_section(J: Dict) -> str:
    """리포트의 'OpenCV 기준선 대비' 절. 같은 소스끼리, 그 소스가 맞추는 지표로 비교한다
    (pnp ↔ 2D, depth ↔ 3D — 각 소스의 v2 는 그 지표를 줄이도록 푼다)."""
    L = ["\n## OpenCV 기준선 대비 (같은 LOO)\n"]
    L.append("OpenCV `calibrateHandEye` 를 정밀화 없이 그대로 쓴 결과. Y 는 솔버가 주지 않으므로 chordal mean 으로 붙였다.\n")
    L.append("| 보드 포즈 소스 | 솔버 | LOO 2D RMS px | LOO 3D RMS mm |")
    L.append("|---|---|---|---|")
    for s, b in J["opencv_baseline"].items():
        for name, v in b["solvers"].items():
            mark = (" ★2D" if name == b["best_2d"] else "") + (" ★3D" if name == b["best_3d"] else "")
            L.append(f"| {s} | {name}{mark} | {_f(v['e2d']['rms'])} | {_f(v['e3d']['rms'])} |")
    L.append("\n**v2 와 비교** (기준선 = 5종 중 결과를 보고 고른 최선 → 기준선에 유리한 보수적 비교):\n")
    L.append("| 소스 | 지표 | OpenCV 최선 | v2 | 변화 |")
    L.append("|---|---|---|---|---|")
    for s, key, unit in (("pnp", "e2d", "px"), ("pnp", "e3d", "mm"), ("depth", "e3d", "mm"), ("depth", "e2d", "px")):
        b = J["opencv_baseline"].get(s)
        lo = (J["sources"].get(s) or {}).get("loo")
        if not b or not lo:
            continue
        best = b["best_2d" if key == "e2d" else "best_3d"]
        if best is None:
            continue
        base = b["solvers"][best][key]["rms"]
        new = lo[key]["rms"]
        main = (s == "pnp" and key == "e2d") or (s == "depth" and key == "e3d")
        name = f"**{key[1:].upper()}**" if main else key[1:].upper()
        L.append(f"| {s} | {name} ({unit}) | {_f(base)} ({best}) | {_f(new)} | {_pct(new, base)} |")
    L.append("\n굵은 지표가 그 소스가 직접 줄이는 지표다. hybrid 는 보드 포즈가 pnp 와 같아 기준선이 따로 없다.")
    return "\n".join(L) + "\n"


def render_report(J: Dict) -> str:
    L = []
    c = J["config"]
    L.append("# Hand-eye 캘리브레이션 v2 리포트\n")
    L.append(f"- 세션: `{J['session']}`  모드: **{c['mode']}**  보드: {c['board_size'][0]}×{c['board_size'][1]}, {c['square_size']} mm")
    L.append(f"- 포즈: 학습 {J['n_train']} / 테스트 {J['n_test']} / 제외 {len(J['excluded'])}  — depth_plane={c['depth_plane']}")
    if J.get("hybrid_sigma"):
        L.append(f"- hybrid σ: {J['hybrid_sigma']['px']:.4f} px, {J['hybrid_sigma']['mm']:.4f} mm")
    if J["excluded"]:
        L.append("\n## 제외 이미지\n")
        L += [f"- {e['pose']}: {e['reason']}" for e in J["excluded"]]

    L.append("\n## 소스별 결과\n")
    L.append(
        "| 소스 | 초기 솔버 | 수렴 (ΔX mm / °) | X 이동 (mm) | X ABC (°) | in-sample 2D RMS px | in-sample 3D RMS mm | 기존 일관성 mm (pnpB / depthB) |"
    )
    L.append("|---|---|---|---|---|---|---|---|")
    for s, r in J["sources"].items():
        m = r["multistart"]
        conv = ("수렴" if m["converged"] else "⚠ 미수렴") + f" ({m['max_dt_mm']:.4f} / {m['max_dr_deg']:.5f})"
        t = r["X"]["t_mm"]
        a = r["X"]["abc_deg"]
        ins = r["in_sample"]
        L.append(
            f"| {s} | {r['init_solver']} | {conv} | {t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f} | {a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f} | "
            f"{_f(ins['e2d']['rms'])} | {_f(ins['e3d']['rms'])} | {_f(ins['legacy_consistency_mm_pnpB'])} / {_f(ins['legacy_consistency_mm_depthB'])} |"
        )

    if J.get("cross_eval"):
        L.append("\n## 교차 평가 (LOO — 빠진 포즈로만 평가)\n")
        L.append("| 학습 소스 | 2D RMS px | 2D p95 px | 3D RMS mm | 3D p95 mm | 3D Z RMS | 3D XY RMS | 3D 최대 mm |")
        L.append("|---|---|---|---|---|---|---|---|")
        for s, r in J["sources"].items():
            lo = r.get("loo")
            if lo:
                L.append(
                    f"| {s} | {_f(lo['e2d']['rms'])} | {_f(lo['e2d']['p95'])} | {_f(lo['e3d']['rms'])} | {_f(lo['e3d']['p95'])} | "
                    f"{_f(lo['ez']['rms'])} | {_f(lo['exy']['rms'])} | {_f(lo['e3d']['max'])} |"
                )
        L.append(f"\n**판정:** {J['verdict']['text']}\n")
        for s, r in J["sources"].items():
            lo = r.get("loo") or {}
            fl = sorted(set(lo.get("flagged_2d", []) + lo.get("flagged_3d", [])))
            if fl:
                L.append(f"- [{s}] 중앙값+3·MAD 초과 포즈 (표시만, 제거 안 함): {', '.join(fl)}")
            if lo.get("unconverged_folds"):
                L.append(f"- [{s}] multi-start 미수렴 fold: {', '.join(lo['unconverged_folds'])}")

    if J.get("opencv_baseline"):
        L.append(opencv_baseline_section(J))

    if any("test" in r for r in J["sources"].values()):
        L.append("\n## 테스트셋 (학습·선택·LOO 에 미사용)\n")
        L.append("| 소스 | 2D RMS px | 3D RMS mm | 3D p95 mm |")
        L.append("|---|---|---|---|")
        for s, r in J["sources"].items():
            if "test" in r:
                L.append(f"| {s} | {_f(r['test']['e2d']['rms'])} | {_f(r['test']['e3d']['rms'])} | {_f(r['test']['e3d']['p95'])} |")

    if any("bootstrap" in r for r in J["sources"].values()):
        L.append("\n## Bootstrap 불확도 (X)\n")
        L.append("| 소스 | 이동 1σ x/y/z mm | 이동 1σ norm mm | 회전 1σ ° | 회전 95% ° |")
        L.append("|---|---|---|---|---|")
        for s, r in J["sources"].items():
            b = r.get("bootstrap")
            if b:
                sx = b["t_sigma_mm"]
                L.append(
                    f"| {s} | {sx[0]:.3f} / {sx[1]:.3f} / {sx[2]:.3f} | {b['t_sigma_norm_mm']:.3f} | {b['rot_sigma_deg']:.4f} | {b['rot_p95_deg']:.4f} |"
                )

    d = J["diagnostics"]
    pdv = d["pose_diversity"]
    L.append("\n## 진단\n")
    ra = pdv["rel_angle_deg"]
    L.append(
        f"- **포즈 다양성**: 상대 회전각 최소/중앙/최대 = {ra['min']:.1f} / {ra['median']:.1f} / {ra['max']:.1f}°, "
        f"30° 미만 쌍 {pdv['frac_pairs_below_30deg'] * 100:.0f}%, 회전축 고유값 {', '.join(f'{v:.3f}' for v in pdv['axis_eigenvalues'])}"
    )
    for w in pdv["warnings"]:
        L.append(f"  - ⚠ {w}")
    iv = d.get("intrinsics_vs_pointcloud_px")
    if iv:
        L.append(
            f"- **K 와 point cloud 정합** (코너 3D 점을 K 로 투영 → 원래 픽셀과의 거리): 중앙값 {iv['median']:.3f}px, p95 {iv['p95']:.3f}px, 최대 {iv['max']:.3f}px"
        )
    pv = d.get("pnp_vs_depth")
    if pv:
        m, sd = pv["dt_mean_mm"], pv["dt_std_mm"]
        L.append(
            f"- **PnP vs depth 보드 포즈** (depth − pnp, 보드 중심 기준): x {m[0]:+.3f}±{sd[0]:.3f}, y {m[1]:+.3f}±{sd[1]:.3f}, "
            f"z {m[2]:+.3f}±{sd[2]:.3f} mm, 회전 {pv['dr_mean_deg']:.3f}±{pv['dr_std_deg']:.3f}°"
        )
        r = pv["dz_vs_z"]
        L.append(
            f"  - ΔZ = a·Z + b 회귀: 기울기 **{r['slope_pct']:+.3f}%** (스케일 비율), 절편 {r['intercept_mm']:+.2f} mm, R² {r['r2']:.2f} (Z {r['z_range_mm'][0]:.0f}~{r['z_range_mm'][1]:.0f} mm)"
        )
    ds = d.get("depth_scale")
    if ds:
        L.append(
            f"- **point cloud 치수 정확도**: 인접 코너 거리 스케일 오차 **{ds['scale_error_pct']:+.3f}%**, "
            f"양 끝 코너 거리 기준 **{ds['span_scale_error_pct']:+.3f}%** "
            "(인접 코너 값은 깊이 노이즈로 위로 치우친다 — 둘의 차이가 크면 노이즈 탓, 양 끝 값이 실제 스케일에 가깝다)"
        )
        for b in ds["by_distance"]:
            L.append(
                f"  - Z {b['z_from']:.0f}~{b['z_to']:.0f} mm ({b['n_images']}장): 인접 {b['scale_error_pct']:+.3f}% / 양 끝 {b['span_scale_error_pct']:+.3f}%"
            )
    dp = d.get("depth_plane")
    if dp:
        L.append(f"- depth_plane: {dp['n_fitted']}장 평면 적합, 인라이어 {_f(dp['inlier_ratio_mean'], 2)}, 평면 잔차 RMS {_f(dp['rms_mean_mm'])} mm")
    return "\n".join(L) + "\n"


def save_final_calibration(session_dir: str, X: np.ndarray, mode: str, extra: Dict) -> Tuple[str, Optional[str]]:
    """calibration_result.json 에 최종 X 저장 — 기존 키(transformation_matrix, tcp_format, mode) 유지.

    기존 파일은 calibration_result.legacy.json 으로 백업한다 (이미 백업이 있으면 덮어쓰지 않음 —
    처음 legacy 결과를 잃지 않으려고). Returns: (저장 경로, 백업 경로 또는 None)
    """
    sp = Path(session_dir)
    path = sp / "calibration_result.json"
    backup = None
    if path.exists():
        bp = sp / "calibration_result.legacy.json"
        if not bp.exists():
            bp.write_text(path.read_text())
            backup = str(bp)
    result = {"transformation_matrix": X.tolist(), "tcp_format": homogeneous_to_tcp(X), "mode": mode}
    result.update(extra)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))
    return str(path), backup
