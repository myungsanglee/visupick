# Hand-Eye Calibration

이 문서는 본 프로그램의 **데이터 수집 탭**에서 수행하는 hand-eye calibration의 원리와, 실제로 그 계산이 코드 안에서 어떻게 이루어지는지를 설명한다. 결과를 로봇으로 직접 확인하는 **검증 탭**은 §5.1 에 있다. 프로그램 사용법이 아니라 "왜 이렇게 동작하는가"를 학습 목적으로 정리한 문서다.

---

## 1. Hand-Eye Calibration이란?

로봇과 카메라를 같이 쓰는 시스템에서, **카메라가 본 좌표를 로봇이 움직일 좌표로 바꾸려면** 둘 사이의 정확한 위치 관계를 알아야 한다. 이 관계를 구하는 작업이 hand-eye calibration이다.

> "Hand"는 로봇의 손(=플랜지/그리퍼)이고, "Eye"는 카메라다. 즉, 손과 눈의 상대 위치를 구하는 작업.

### 왜 필요한가

카메라는 픽셀 좌표나 카메라 좌표계의 3D 좌표(예: `(120mm, -40mm, 850mm)`)를 출력한다. 그런데 로봇은 자기 베이스(또는 플랜지) 좌표계를 기준으로 움직인다. 카메라가 "여기 물체가 있어!"라고 알려줘도, 그 위치가 로봇 입장에서 어디인지 모르면 로봇은 갈 수 없다.

Hand-eye calibration은 다음 변환 행렬 중 하나를 구한다:

- **Eye-to-Hand**: `T_cam2base` — 카메라 좌표계 → 로봇 베이스 좌표계
- **Eye-in-Hand**: `T_cam2gripper` — 카메라 좌표계 → 로봇 플랜지(엔드이펙터) 좌표계

이 4×4 동차 변환 행렬(homogeneous transformation matrix)이 곧 "정답"이다.

### 4×4 변환 행렬 복습

```
T = [ R  t ]    R: 3x3 회전 행렬
    [ 0  1 ]    t: 3x1 평행이동 벡터
```

이 행렬 하나로 회전과 이동을 동시에 표현한다.

**좌표계(frame)란?** 원점 + XYZ 축 방향의 묶음이다. 로봇 베이스에 하나, 그리퍼에 하나, 카메라에 하나, 체커보드에 하나 — **같은 물리적 점이라도 어느 좌표계에서 재느냐에 따라 숫자가 달라진다**. 변환 행렬은 그 숫자를 다른 좌표계의 숫자로 바꿔주는 "번역기"다.

**표기 읽는 법 (이 코드베이스 전체 공통):** `T_a2b` = "a 좌표계의 점을 b 좌표계 숫자로 바꾸는 변환".

```python
p_in_b = T_a2b @ p_in_a          # 점 옮기기 (p 는 (x,y,z,1) 동차좌표)
T_a2c  = T_b2c @ T_a2b           # 연쇄: a→b→c. 행렬은 오른쪽부터 적용된다
T_b2a  = np.linalg.inv(T_a2b)    # 역행렬 = 반대 방향 변환
```

`2`(to) 를 기준으로 안쪽 글자가 맞물리면 (`b2c @ a2b` → `a2c`) 옳게 합성한 것이다. 이 문서(그리고 다른 문서들)의 모든 수식은 이 규칙 하나로 검산할 수 있다.

---

## 2. 두 가지 방식: Eye-in-Hand vs Eye-to-Hand

### 2.1 Eye-in-Hand (카메라가 로봇에 붙어있음)

```
   [Robot Base]
        │
        │ T_gripper2base  (로봇이 알려주는 값)
        ▼
   [Gripper/Flange]
        │
        │ T_cam2gripper   ★ 우리가 구하려는 값
        ▼
   [Camera]
        │
        │ T_target2cam    (카메라로 측정)
        ▼
  [Checkerboard]
```

- **카메라가 로봇 손에 장착**되어 있는 경우.
- 로봇이 움직일 때 카메라도 같이 움직인다.
- 캘리브레이션 중에는 **체커보드를 월드(작업대)에 고정**하고 로봇을 여러 자세로 움직이면서 사진을 찍는다.
- 모든 자세에서 체커보드의 베이스 좌표는 일정해야 하므로, 이 일관성을 이용해 `T_cam2gripper`를 푼다.

**언제 쓰나?** 로봇이 시야를 바꿔가며 봐야 하는 작업 (검사, 추적, 좁은 공간 검색 등).

### 2.2 Eye-to-Hand (카메라가 외부에 고정)

```
   [Robot Base]                [Camera]
        │                          │
        │ T_gripper2base          │ T_target2cam
        ▼                          ▼
   [Gripper] ──── T_target2gripper ──── [Checkerboard]
                  (체커보드가 그리퍼에 붙어있음)

   ★ 구하려는 값: T_cam2base
```

- **카메라가 작업대 위 같은 외부에 고정**되어 있는 경우.
- 카메라는 안 움직이고 로봇만 움직인다.
- 캘리브레이션 중에는 **체커보드를 로봇 그리퍼(플랜지)에 부착**하고 로봇을 여러 자세로 움직이면서 사진을 찍는다.
- 모든 자세에서 체커보드의 그리퍼 기준 위치는 일정해야 하므로, 이 일관성을 이용해 `T_cam2base`를 푼다.

**언제 쓰나?** 빈 픽킹(bin picking), 작업 영역이 고정된 픽 앤 플레이스, 컨베이어 등.

> **본 프로그램의 기본 모드는 Eye-to-Hand**다. 사용자가 [main.py](../main.py) UI에서 콤보박스로 변경할 수 있다.

### 2.3 수학적 표현 (AX = XB 문제)

두 방식 모두 결국 같은 형태의 행렬 방정식을 푼다:

```
A_i · X = X · B_i        (i = 1, 2, ..., N)
```

- `X`: 우리가 구하려는 hand-eye 변환 (`T_cam2gripper` 또는 `T_cam2base`).
- `A_i`: 로봇 자세 i와 j 사이의 상대 변환 (로봇이 알려준 값에서 계산).
- `B_i`: 카메라 자세 i와 j 사이의 상대 변환 (체커보드를 측정해서 계산).

이 식의 의미는 직관적이다. "로봇이 A만큼 움직였을 때 카메라가 본 변화 B는, hand-eye 변환 X로 연결되어야 한다." 이 방정식을 여러 쌍에 대해 풀면 X를 결정할 수 있다.

**이 식이 왜 성립하는지 (Eye-in-Hand 로 유도):** 체커보드는 월드에 고정이므로, 어느 자세에서 계산하든 "베이스 기준 체커보드 자세"는 같아야 한다:

```
T_target2base = T_gripper2base(i) · X · T_target2cam(i)     ← 모든 자세 i 에서 동일한 값
```

(오른쪽부터 읽으면: 체커보드→카메라→그리퍼→베이스. 1절의 합성 규칙 그대로다.) 자세 i 와 j 에 대해 등식을 놓고 정리하면:

```
T_g2b(i) · X · T_t2c(i) = T_g2b(j) · X · T_t2c(j)

→  [T_g2b(j)⁻¹ · T_g2b(i)] · X  =  X · [T_t2c(j) · T_t2c(i)⁻¹]
         └────── A ──────┘               └────── B ──────┘
```

즉 **A = "로봇이 얼마나 움직였나"** (로봇이 보고한 TCP 로 계산), **B = "카메라가 본 세상이 얼마나 움직였나"** (체커보드 측정으로 계산). 미지수는 X 하나뿐이고, 자세 쌍이 많을수록 과결정계가 되어 노이즈에 강해진다 — 3.2절에서 자세를 10개 이상 다양하게 모으라는 이유다.

OpenCV의 `cv2.calibrateHandEye()` 함수가 이 문제를 푸는 알고리즘을 5가지나 제공한다:
- **TSAI** (Tsai-Lenz, 1989) — 가장 고전적
- **PARK** (Park-Martin, 1994) — 회전을 lie algebra로 푸는 방식
- **HORAUD** (Horaud-Dornaika, 1995) — 비선형 최적화
- **ANDREFF** (Andreff et al., 1999) — 동시에 R과 t 추정
- **DANIILIDIS** (Daniilidis, 1999) — dual quaternion 기반

본 프로그램은 **모두 시도해보고 가장 일관성이 좋은 결과를 자동 선택**한다 (4.4절 참고).

---

## 3. 데이터 수집 방식

본 프로그램의 데이터 수집 탭이 하는 일을 단계별로 보자.

### 3.1 한 포즈에서 수집되는 것

"캡처" 버튼을 누를 때마다 다음 데이터를 한 묶음으로 저장한다:

| 항목 | 설명 |
|---|---|
| `tcp.json` | 로봇이 보고한 현재 TCP 위치 `(x, y, z, A, B, C)` (mm, deg) |
| `image.png` | Zivid 카메라의 2D 컬러 이미지 (BGR) |
| `pointcloud.zdf` | Zivid 원본 3D 프레임 (재처리 가능하도록 보관) |
| `pointcloud_xyz.npy` | (H, W, 3) 모양의 3D 포인트 클라우드 (mm 단위 XYZ) |
| `intrinsics.json` | 세션당 한 번 저장하는 카메라 내부 파라미터 |

저장 디렉토리 구조 ("새 세션 시작" 시 폴더명을 물어본다 — 기본값은 `session_YYYYMMDD_HHMMSS`, 원하는 이름으로 변경 가능):
```
data/session_YYYYMMDD_HHMMSS/
├── intrinsics.json
├── pose_001/
│   ├── tcp.json
│   ├── image.png
│   ├── pointcloud.zdf
│   └── pointcloud_xyz.npy
├── pose_002/ ...
```

해당 코드:
- 캡처 트리거: [main.py:454](../main.py#L454) `_capture()`
- 저장: [main.py:496](../main.py#L496) `_save_pose()`
- 2D 이미지 추출: [zivid_camera.py:102](../zivid_camera.py#L102) `frame_to_2d_image()`
- 포인트 클라우드 추출: [zivid_camera.py:119](../zivid_camera.py#L119) `frame_to_point_cloud()`

### 3.2 좋은 데이터를 수집하는 원칙

Hand-eye calibration의 정밀도는 알고리즘보다 **데이터 다양성**에 훨씬 크게 좌우된다.

- 자세를 충분히 다양하게: 같은 위치에서 회전만 살짝 바꾼 자세는 사실상 정보가 없다. **회전축이 다른 자세**를 섞어야 한다.
- 카메라 시야 안에 체커보드가 또렷이 보이게.
- **최소 10개**, 가능하면 15~20개 자세를 권장.
- 체커보드가 너무 멀거나 너무 비스듬하면 검출 정밀도가 떨어진다.

수집 품질 관리용 UI 기능 (수집된 포즈 테이블):

- **더블클릭** → 그 포즈에 저장했던 이미지와 체커보드 검출 결과를 다시 보여줌 (리뷰 모드 — 카메라 연결 없이도 동작). "캡처"를 누르면 실시간 화면으로 복귀.
- **Delete 키 또는 행의 ✕ 버튼** → 잘못 수집한 포즈를 폴더째 삭제. 삭제된 번호는 재사용하지 않아 남은 데이터와 섞이지 않는다 (번호에 빈 구멍이 생겨도 캘리브레이션은 폴더 스캔 방식이라 무해).

### 3.3 KUKA TCP를 4×4 행렬로 변환

KUKA는 TCP 자세를 `(X, Y, Z, A, B, C)`로 표시한다. 여기서 `A=Rz`, `B=Ry`, `C=Rx`이고 **Z-Y-X 순서의 내재 회전(intrinsic rotation)**이다.

[calibration.py:19](../calibration.py#L19) `tcp_to_homogeneous()`:

```python
def tcp_to_homogeneous(tcp: Dict[str, float]) -> np.ndarray:
    t = np.array([tcp["x"], tcp["y"], tcp["z"]])
    a_rad = np.radians(tcp["a"])
    b_rad = np.radians(tcp["b"])
    c_rad = np.radians(tcp["c"])
    rot = Rotation.from_euler("ZYX", [a_rad, b_rad, c_rad])
    R = rot.as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T
```

핵심은 `Rotation.from_euler("ZYX", ...)` 한 줄. KUKA의 오일러 각 규칙을 정확히 맞춰야 이후 모든 계산이 옳아진다.

---

## 4. 계산 과정

이제 본격적으로 데이터를 갖고 hand-eye 변환을 푸는 과정을 보자. 구현은 [calibration.py:313](../calibration.py#L313) `compute_hand_eye()`에 있다 — 데이터 로드는 [calibration.py:200](../calibration.py#L200) `load_legacy_observations()`, 풀이는 `solve_hand_eye_legacy()` 로 나뉘어 있다.

> 이 장은 GUI 가 쓰는 **기존 방식(legacy)** 이다. 이 방식의 지표가 왜 낙관적인지, 그리고 그것을 고친 새 방식(X·Y 공동 정밀화 + 빠진 포즈 검증)은 [7장](#7-새-방식-v2--xy-공동-정밀화와-빠진-포즈-검증) 에 있다.

### 4.1 각 포즈에서 체커보드 자세 추정 (`T_target2cam`)

각 `pose_XXX` 폴더에서 다음을 한다:

#### (a) 2D 코너 검출

OpenCV의 `findChessboardCorners`로 체커보드 내부 코너의 픽셀 좌표를 찾고, `cornerSubPix`로 서브픽셀 정밀도로 보정한다.

[zivid_camera.py:189](../zivid_camera.py#L189) `detect_checkerboard()`:

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
found, corners = cv2.findChessboardCorners(gray, board_size, flags)
if found:
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
```

여기서 `board_size`는 **내부 코너 수**다. 8×6 체커보드라면 가로로 8개, 세로로 6개 = 총 48개 코너.

#### (b) 코너 픽셀 → 3D 좌표

일반적으로는 `cv2.solvePnP`로 카메라 내부 파라미터와 2D 코너만 가지고 자세를 추정한다. 하지만 본 프로그램은 **Zivid 3D 카메라가 제공하는 포인트 클라우드를 직접 활용**한다. 이게 일반적인 구현과 다른 점이다.

각 2D 코너 픽셀 `(px, py)` 위치에서, 포인트 클라우드의 같은 픽셀이 가지는 3D 좌표를 가져온다. 다만 단일 픽셀은 노이즈가 크므로 **주변 7×7 패치의 평균**을 사용한다.

[calibration.py:70](../calibration.py#L70) `_sample_3d_at_pixel()`:

```python
def _sample_3d_at_pixel(xyz, px, py, patch=3):
    h, w = xyz.shape[:2]
    x0, x1 = max(0, px - patch), min(w, px + patch + 1)
    y0, y1 = max(0, py - patch), min(h, py + patch + 1)
    region = xyz[y0:y1, x0:x1].reshape(-1, 3)
    valid = region[~np.any(np.isnan(region), axis=1)]
    if len(valid) == 0:
        return None
    return valid.mean(axis=0)
```

#### (c) 평면 제약 활용

체커보드는 **평면**이다. 이 사실을 강제하면 노이즈가 더 줄어든다. 모든 코너의 3D 점에 SVD 평면 피팅을 한 뒤, 각 점을 그 평면 위로 수직 투영한다.

[calibration.py:90](../calibration.py#L90) `_fit_plane()` — SVD로 최적 평면 구하기:

```python
def _fit_plane(points):
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1]   # 가장 작은 특이값 방향 = 평면 법선
    return centroid, normal
```

> **왜 SVD의 마지막 행이 법선인가?** SVD는 점들을 가장 잘 설명하는 직교 축들을 분산이 큰 순으로 정렬한다. 점들이 평면 위에 있으면, 평면 안에서의 분산은 크고 평면에 수직인 방향의 분산은 거의 0이다. 그래서 가장 작은 특이값에 해당하는 방향이 법선이 된다.

#### (d) Rigid transform (체커보드 좌표계 → 카메라 좌표계)

이제 두 점 집합이 있다:
- `obj_points`: 체커보드 자체 좌표계에서의 코너 위치 (예: 25mm 간격으로 격자).
- `cam_points`: 카메라 좌표계에서 측정한 3D 좌표.

이 둘 사이의 강체 변환(rigid transform: 회전 + 이동, 크기 변화 없음)을 SVD 한 번으로 푼다. 이게 곧 `T_target2cam`이다.

[calibration.py:177](../calibration.py#L177):

```python
obj_centroid = obj_points.mean(axis=0)
cam_centroid = cam_points.mean(axis=0)
obj_centered = obj_points - obj_centroid
cam_centered = cam_points - cam_centroid

H = obj_centered.T @ cam_centered
U, _, Vt = np.linalg.svd(H)
R = Vt.T @ U.T
if np.linalg.det(R) < 0:    # 반사(reflection) 방지
    Vt[-1, :] *= -1
    R = Vt.T @ U.T

t = cam_centroid - R @ obj_centroid
```

이게 **Kabsch 알고리즘**이다. 점 대응이 알려진 두 집합 사이의 최적 회전을 닫힌 형태로 푸는 고전 알고리즘이다.

> **3D 직접 사용 vs `solvePnP`?**  
> `solvePnP`는 2D 픽셀과 카메라 내부 파라미터(왜곡 포함)에 의존한다. 카메라 캘리브레이션이 약간만 어긋나도 자세가 흔들린다. 반면 Zivid 같은 3D 카메라는 각 픽셀의 정확한 3D 좌표를 알려주므로 `solvePnP`를 우회하고 **3D-3D 매칭**으로 갈 수 있다. 더 직접적이고 보통 더 정밀하다. 포인트 클라우드 파일이 없을 때만 `solvePnP` fallback으로 떨어진다 ([calibration.py:275](../calibration.py#L275)).

### 4.2 OpenCV `calibrateHandEye()` 호출

여기까지 하면 각 포즈마다 두 변환이 모인다:
- `T_gripper2base` (TCP에서 변환)
- `T_target2cam` (위에서 추정)

Eye-to-Hand 모드에서는 전자를 역행렬로 뒤집어서 `T_base2gripper` 형태로 넣는다.

**왜 뒤집으면 같은 함수로 풀리나?** 두 모드는 "무엇이 고정이고 무엇이 움직이는가"만 대칭으로 바뀐 문제다:

| | 체커보드 | 카메라 |
|---|---|---|
| Eye-in-Hand | 월드에 고정 | 그리퍼에 부착 (움직임) |
| Eye-to-Hand | 그리퍼에 부착 (움직임) | 월드에 고정 |

그리퍼→베이스 변환을 역행렬로 뒤집어 "베이스가 그리퍼 기준으로 움직인 것"처럼 보면, Eye-to-Hand 문제가 Eye-in-Hand 와 **정확히 같은 AX=XB 꼴**이 된다. OpenCV 의 `calibrateHandEye` 가 모드 인자 없이 함수 하나만 제공하는 이유이고, 입력만 바꿔 넣으면 되는 이유다.

[calibration.py:379](../calibration.py#L379):

```python
if mode == "eye_to_hand":
    R_in_list = [R_g.T for R_g in R_gripper2base_list]
    t_in_list = [-R_g.T @ t_g for R_g, t_g in zip(R_gripper2base_list, t_gripper2base_list)]
elif mode == "eye_in_hand":
    R_in_list = R_gripper2base_list
    t_in_list = t_gripper2base_list
```

### 4.3 5가지 알고리즘 모두 시도

[calibration.py:499](../calibration.py#L499) `_try_all_methods()`:

```python
methods = {
    "TSAI":       cv2.CALIB_HAND_EYE_TSAI,
    "PARK":       cv2.CALIB_HAND_EYE_PARK,
    "HORAUD":     cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF":    cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
for name, method in methods.items():
    R_out, t_out = cv2.calibrateHandEye(R_in_list, t_in_list,
                                         R_target2cam_list, t_target2cam_list,
                                         method=method)
    # ... 일관성 평가
```

각 알고리즘은 같은 문제를 다른 방식으로 푸는데, 데이터의 특성에 따라 잘 맞는 알고리즘이 다르다. 그래서 **다 돌려보고 평가지표가 가장 좋은 것을 선택**한다.

### 4.4 결과의 일관성 평가

평가지표: "체커보드의 위치가 모든 포즈에서 같은 곳에 있어야 한다"는 사실을 이용한다.

- **Eye-to-Hand**: 체커보드는 그리퍼에 붙어 있으므로 **그리퍼 좌표계 기준 체커보드 위치는 모든 포즈에서 같아야 한다**.
- **Eye-in-Hand**: 체커보드는 월드에 고정이므로 **베이스 좌표계 기준 체커보드 위치가 모든 포즈에서 같아야 한다**.

각 포즈에서 체커보드 위치를 계산해보고, **그 값들의 분산**이 작을수록 좋은 결과다.

[calibration.py:738](../calibration.py#L738) `_evaluate_hand_eye()`:

```python
for R_in, t_in, R_tc, t_tc in zip(...):
    T_in, T_tc = ...   # 4x4로 묶음
    T_target_in_ref = T_in @ T_result @ T_tc   # Eye-to-Hand: 그리퍼 기준, Eye-in-Hand: base 기준
    target_in_ref_list.append(T_target_in_ref[:3, 3])

target_array = np.array(target_in_ref_list)
mean_pos = target_array.mean(axis=0)
deviations = np.linalg.norm(target_array - mean_pos, axis=1)
return float(deviations.mean()), deviations.tolist()
```

평균 편차(mm 단위)가 작을수록 결과가 일관적이다. 잘 캘리브레이션된 시스템에서 보통 **1mm 이하**가 나오면 양호하다.

### 4.5 비선형 정밀화 (Non-Linear Optimization)

OpenCV의 5개 알고리즘은 모두 닫힌 형태의 해법이지만, 노이즈가 있으면 진짜 최적해는 아니다. 그래서 가장 좋은 결과를 초기값으로 두고 **비선형 최적화로 한 번 더 다듬는다**.

목적 함수는 4.4의 일관성 지표 자체. "각 포즈에서 계산한 체커보드 위치의 분산"을 최소화한다.

[calibration.py:693](../calibration.py#L693) `_refine_hand_eye()`:

```python
def residuals(params):
    T_est = _unpack_T(params)
    T_chain = T_in_arr @ T_est @ T_tc_arr
    positions = T_chain[:, :3, 3]
    mean_pos = positions.mean(axis=0)
    return (positions - mean_pos).flatten()

result = least_squares(residuals, _pack_T(T_init), method="lm", max_nfev=500)
```

`scipy.optimize.least_squares`의 Levenberg-Marquardt 알고리즘으로 푼다. 회전은 6개의 자유 파라미터(rotation vector 3 + translation 3)로 압축해서 다룬다 ([`_pack_T`](../calibration.py#L596), [`_unpack_T`](../calibration.py#L602)).

### 4.6 Greedy outlier 제거

자세 중에 측정 오차가 유난히 큰 게 섞일 수 있다 (체커보드가 흔들렸거나, 거리가 너무 멀었거나, 픽셀 노이즈가 컸거나). 이런 자세를 그대로 두면 다른 좋은 자세까지 끌려간다.

[calibration.py:396-465](../calibration.py#L396-L465)의 루프:

1. 모든 포즈로 캘리브레이션한다.
2. 포즈별 잔차(체커보드 위치 편차)를 계산한다.
3. **가장 잔차가 큰 포즈 하나를 빼고** 다시 캘리브레이션한다.
4. 평균 잔차가 줄어들면 채택, 그렇지 않으면 종료.
5. 이를 반복하되 **최소 8개 또는 원본의 절반**까지만 줄인다.

```python
while True:
    # ... 현재 keep_idx로 캘리브레이션
    refined_metric, refined_per_pose = _evaluate_hand_eye(...)
    
    if refined_metric < best_metric:
        best_T = refined_T; best_metric = refined_metric
    else:
        break   # 더 안 좋아짐 → 종료
    
    # 가장 큰 잔차 포즈 제거
    max_idx = int(np.argmax(refined_per_pose))
    keep_idx.pop(max_idx)
```

이 단계를 통해 실측 오차가 4mm 수준이던 결과가 0.2mm 수준까지 떨어지는 것을 확인했다.

### 4.7 결과 리포트 — 무엇을 어떻게 풀었는지 보여주기

`compute_hand_eye(return_metric=True)` 는 변환 행렬만이 아니라 **과정을 설명하는 리포트**를 함께 반환하고, 데이터 수집 탭의 결과 창이 이를 표시한다:

| 항목 | 키 | 의미 |
|---|---|---|
| 실제 자세추정 방식 | `pose_method_counts` | `auto` 로 돌렸을 때 **실제로** 3D 직접 매칭을 썼는지 solvePnP 로 폴백했는지 (포즈 수까지) |
| 채택된 알고리즘 | `algorithm` / `algorithm_initial` | OpenCV 5종 중 최종 채택(예: `DANIILIDIS+NLO`)과 1차 선택 |
| ① 1차 오차 | `metric_initial_raw` | OpenCV 알고리즘 결과 그대로 (전체 포즈, 정밀화 전) |
| ② 정밀화 후 | `metric_initial` | 비선형 정밀화(4.5) 적용 후 (전체 포즈) |
| ③ 최종 오차 | `metric_mean` | greedy outlier 제거(4.6)까지 마친 값 |
| 제외된 포즈 | `n_removed`, `removed_poses` | 몇 개를 왜 뺐는지 추적 |

실측 예 (33 포즈, eye-to-hand, Zivid):

```
포즈 추정: auto → 3D 직접 매칭(SVD) 33개
사용 포즈: 16 / 33   (outlier 제외 17개: pose_017, pose_005, ... 외 12개)
Hand-eye 알고리즘: DANIILIDIS+NLO
  ① 1차 (OpenCV DANIILIDIS 결과) : 0.488 mm
  ② 비선형 정밀화(NLO) 후        : 0.316 mm
  ③ 최종 (outlier 제거 후)       : 0.147 mm
  → 개선: 0.488 → 0.147 mm (70% 감소)
```

**왜 이걸 보여주나:** `auto` 는 편하지만 "그래서 무엇을 썼는지" 감춰버린다. 또 최종 숫자만 보면 **개선 알고리즘(4.5·4.6)이 실제로 기여했는지** 알 수 없다. 세 단계 오차를 나란히 보여주면 어느 단계가 효과가 있었는지, 포즈를 너무 많이 버리지는 않았는지 사용자가 판단할 수 있다.

---

## 5. 전체 흐름 요약

```
[데이터 수집]                    [계산]
                                 │
사용자 → "캡처" 버튼 ──┐         ▼
                       │   각 pose_XXX 폴더에서:
Zivid → 2D 이미지      │    ① cv2.findChessboardCorners → 2D 코너
      → 3D 포인트클라우드│    ② 코너 픽셀의 3D 좌표 (패치 평균)
                       │    ③ 평면 피팅 + 투영
KUKA → TCP (X,Y,Z,A,B,C)│   ④ Kabsch (SVD) → T_target2cam
                       │    ⑤ tcp_to_homogeneous → T_gripper2base
                       │
저장: tcp.json,        │   모든 포즈 모이면:
      image.png,       └─→ ⑥ cv2.calibrateHandEye (5가지 다 시도)
      pointcloud.zdf,      ⑦ 일관성 평가 → 최선 선택
      pointcloud_xyz.npy   ⑧ 비선형 최적화로 정밀화
                           ⑨ Greedy outlier 제거 반복
                           ▼
                      T_cam2base (또는 T_cam2gripper)
                      → calibration_result.json 저장
```

### 5.1 검증 탭 — 계산 결과를 로봇으로 확인하기

캘리브레이션 리포트의 오차 수치(§4.4)는 "수집한 포즈끼리 얼마나 일관되는가"일 뿐, **실제로 로봇이 카메라가 본 점에 가는지**는 직접 보내 봐야 안다. 검증 탭이 그 일을 한다. 체커보드를 작업 영역에 두고, 카메라로 본 한 점(0번 코너)의 로봇 좌표를 계산한 뒤, 로봇을 그 점으로 보내 그리퍼 끝이 코너에 오는지 눈으로 확인한다.

**흐름** ([main.py:686](../main.py#L686) `VerificationTab`):

```
캡처(C) ── 체커보드 코너 검출 → 0번 코너 픽셀 → 그 픽셀의 3D 점 (카메라 좌표계, mm)
        └─ 주변 패치 평면 피팅 → 법선 (카메라 좌표계)                 [main.py:999]
타겟 위치 계산 ── cam_to_base → 코너·법선을 로봇 base 좌표계로        [main.py:1085]
              ├─ ① 타겟 위치 (회전 유지): 위치 = 코너, 회전 = 지금 TCP 그대로
              └─ ② 수직 접근 자세 (법선): Tool +Z = −법선 (compute_approach_pose)
타겟으로 이동 ── 콤보로 ①/② 선택 + 표면 위 여유 적용 → 확인창 → 모션 큐
```

화면 아래 큰 버튼 줄이 이 순서 그대로 `[캡처 (C)] [타겟 위치 계산] [타겟으로 이동]` 이다. 이동에 쓰는 설정(이동 대상, 표면 위 여유, 방식·속도·접근/철수·Z 최소)과 Home·비상정지는 오른쪽 패널 맨 아래 `로봇 이동 (타겟 확인)` 그룹에 있다. '타겟으로 이동' 은 타겟을 계산해야 켜진다.

용어:

- **0번 코너**: OpenCV `findChessboardCorners` 가 돌려주는 내부 코너 목록의 첫 번째 점. 화면에 빨간 원과 "0" 으로 표시된다.
- **법선(normal)**: 면에 수직인 단위 벡터. 여기서는 체커보드 면의 바깥쪽(카메라 쪽)을 향한다. 코너 주변 3D 점들에 평면을 맞춰 구한다([main.py:1060](../main.py#L1060) `estimate_normal_at_pixel`).
- **TCP(Tool Center Point)**: 로봇이 "위치"라고 말하는 기준점. 우리 셀은 Tool 1 = 그리퍼 끝(플랜지에서 Z 약 210mm)이다. 그래서 이동하면 **그리퍼 끝**이 목표점에 온다.
- **Tool +Z**: TCP 좌표계의 Z축. 이 프로젝트는 그리퍼가 Tool +Z 방향으로 물체에 다가간다고 가정한다([calibration.py:613](../calibration.py#L613) `compute_approach_pose`).

**이동 버튼은 빈 픽킹 탭 "선택 위치로 이동" 과 같은 함수다.** 이동 로직 [robot_control_mixin.py:1219](../robot_control_mixin.py#L1219) `_execute_move` 를 빈 픽킹·CAD 매칭·검증 세 탭이 공유하고, 검증 탭은 **어디로 갈지**([main.py:947](../main.py#L947) `_move_target`)만 정한다. 그래서 안전장치도 똑같이 따라온다 — 모션 잠금, Z 최소 한계(목표와 접근 지점 둘 다), AUT 모드 속도 50% 상한, 이동 전 확인창, Space 비상정지. 같은 기능을 탭마다 복사해 두면 한쪽만 고쳐져 안전 동작이 어긋나기 쉬워서, 한 벌만 두고 공유한다([bin_picking.md §10.5](bin_picking.md#105-공통-로봇-제어-mixin)).

**왜 "회전 유지" 가 기본인가.** ①은 손목 자세를 바꾸지 않고 위치만 옮긴다. 로봇이 어떻게 움직일지 예측하기 쉽고, 손목이 크게 돌며 케이블·호스가 걸릴 일이 없다. 처음 확인할 때 가장 안전하다. ②는 그리퍼 축을 체커보드 면에 수직으로 세우는 자세로, 빈 픽킹 "법선" 모드가 쓰는 것과 같은 계산이다. 법선을 구하지 못하면(코너 주변 3D 점 부족) ②는 콤보에서 비활성화된다([main.py:969](../main.py#L969)).

**표면 위 여유(mm).** 계산된 점은 체커보드 **표면 위의 점**이다. 그대로 가면 그리퍼 끝이 판에 닿고, 캘리브레이션에 몇 mm 오차가 있으면 판을 누른다. 그래서 기본 10mm 앞에서 멈춘다. 물러나는 방향은 그리퍼가 다가가는 방향의 반대, 즉 Tool −Z 다. 목표 자세의 회전 행렬을 R 이라 하면 Tool Z축은 R 의 세 번째 열 **z** = R[:, 2] 이고(4×4 변환의 왼쪽 위 3×3 이 회전 — §1 "4×4 변환 행렬 복습"),

```
p_멈춤 = p_표면 − h · z          (h = 여유 mm)
```

이 식은 접근/철수 지점을 구하는 [robot_control_mixin.py:1366](../robot_control_mixin.py#L1366) `_compute_approach_position` 과 같은 계산이다. 회전(A, B, C)은 그대로 둔다.

판에서 실제로 떨어지는 높이는 자세에 따라 다르다. 판의 바깥 법선을 **n** 이라 하면, 멈춘 점이 면에서 떨어진 거리는 (p_멈춤 − p_표면)·**n** = −h(**z**·**n**) 이다.
- ②수직 접근 자세는 **z** = −**n** 이므로 −h(−**n**·**n**) = h. 정확히 h mm 위다.
- ①회전 유지는 Tool Z축이 면에 수직이 아닐 수 있다. Tool +Z 와 판을 향하는 방향(−**n**) 사이 각도를 θ 라 하면 **z**·**n** = −cos θ 이므로 높이는 h·cos θ 이고, 나머지 h·sin θ 만큼은 옆으로 비켜난다. 카메라가 거의 수직으로 내려다보는 자세에서 캡처했다면 θ 가 작아 차이가 미미하다. 정밀하게 XY 를 재려면 여유를 0 에 가깝게 두거나 ②를 쓴다.

**새 캡처는 이전 타겟을 지운다** ([main.py:976](../main.py#L976) `_clear_move_targets`, 호출은 [main.py:1008](../main.py#L1008)). 체커보드를 옮긴 뒤 예전 계산값으로 로봇이 가는 일을 막기 위해서다. 캡처가 실패해도 먼저 지운다.

**확인하는 법.** T1 모드에서 속도를 낮추고 이동한다. 그리퍼 끝이 0번 코너 바로 위(여유만큼)에 오면 정상이다. 옆으로 어긋난 거리가 이 캘리브레이션의 실제 XY 오차다.
- "접근/철수 사용" 이 켜져 있으면 **접근 → 목표 → 철수**가 한 번에 큐에 들어간다. 목표에서 멈춰 보려면 T1 에서 목표에 닿을 때 시작 버튼을 놓거나, 체크를 끄고 단일 이동으로 보낸다.
- 단일 이동 뒤에는 "Home으로 이동" 으로 돌아온다.
- Tool 데이터(TCP 정의)가 틀려도 같은 모양으로 어긋난다. 오차가 크면 SmartPAD 의 Tool 1 값도 확인한다.

검증: [tests/test_verification_move.py](../tests/test_verification_move.py) — 가짜 로봇으로 버튼 활성/비활성, 여유가 Tool −Z 로 적용되는지(②는 법선 방향으로 정확히 h), 법선 없을 때 ② 비활성, 큐에 들어가는 모션(단일 / 접근·목표·철수), Z 한계 차단, 세 탭이 이동 함수 한 벌을 공유하는지를 확인한다. 실제 로봇 확인은 아직 하지 않았다.

---

## 6. 알아두면 좋은 개념

### 6.1 동차 좌표(Homogeneous coordinates)

3D 점 `(x, y, z)`를 4차원 `(x, y, z, 1)`로 표기하면, 회전과 이동을 **하나의 4×4 행렬 곱셈**으로 합칠 수 있다. Hand-eye 분야에서 모든 포즈를 4×4로 다루는 이유가 이것이다.

### 6.2 좌표계 변환 표기법

이 코드베이스에서는 변환을 `T_a2b` 형태로 표기한다 — "a 좌표계의 점을 b 좌표계로 옮기는 변환".

```python
p_in_b = T_a2b @ p_in_a
```

연쇄 합성:
```python
T_a2c = T_b2c @ T_a2b      # 행렬은 오른쪽 → 왼쪽으로 적용
```

### 6.3 회전 표현 종류

| 표현 | 자유도 | 장단점 |
|---|---|---|
| 오일러 각 (X,Y,Z 등) | 3 | 직관적, 짐벌락 위험 |
| 회전 행렬 (3×3) | 9 (제약 6) | 합성이 행렬곱, 보간 어려움 |
| 회전 벡터 (rotvec / axis-angle) | 3 | 최적화에 좋음 |
| 쿼터니언 | 4 (제약 1) | 보간/합성 모두 깔끔 |

본 코드에서는 KUKA 입력은 오일러, 내부 계산은 회전 행렬, 비선형 최적화 시에는 회전 벡터로 변환해 쓴다.

### 6.4 카메라 내부 파라미터 (Intrinsics)

- **camera_matrix**: `fx, fy` (초점거리), `cx, cy` (광축 중심).
- **dist_coeffs**: 렌즈 왜곡 계수 (`k1, k2, p1, p2, k3`).

본 프로그램에서는 3D 직접 매칭을 쓰기 때문에 이 값이 보조용이다 (`solvePnP` fallback에서만 본격적으로 쓰임). [zivid_camera.py:150](../zivid_camera.py#L150) `get_intrinsics()`에서 Zivid SDK가 제공한 값을 받아 저장한다.

### 6.5 왜 3D 카메라는 거리와 무관하게 mm 단위 절대 측정이 가능한가?

본 시스템의 매칭(체커보드 자세 추정, CAD-scene 매칭 모두)이 잘 동작하는 **근본적 이유**다. 이해해두면 왜 일반 RGB 카메라보다 3D 카메라가 빈 픽킹에 압도적으로 유리한지 명확해진다.

#### 2D 카메라의 한계: 원근 모호성 (Perspective Ambiguity)

```
       카메라
        ●
       /|\
      / | \      ← 같은 픽셀 크기로 보이는 두 물체
     /  |  \
   📦   📦📦
  가까이  멀리
  (작음) (큼)
```

일반 2D 카메라 픽셀은 **빛의 강도(밝기)만** 담는다. 결과:

- 멀리 있는 큰 물체와 가까이 있는 작은 물체가 **사진상 똑같은 크기**로 보인다.
- 절대 크기를 알 수 없음 → 매칭 시 6DoF pose 외에 **scale 1개 자유도가 추가**되어 7DoF 문제가 된다.
- 이 모호성을 풀려면 객체의 실제 크기를 미리 알거나(예: 체커보드 한 칸 25mm), 별도 깊이 정보가 필요.

#### Zivid 3D 카메라의 차이

각 픽셀이 **(R, G, B, X, Y, Z)** — 색상 + **mm 단위 절대 3D 좌표**를 함께 담는다:

- 가까이 있으면 → 픽셀의 Z 값이 작음 (예: 500mm)
- 멀리 있으면 → 픽셀의 Z 값이 큼 (예: 1500mm)
- **물체의 실제 크기는 두 경우 모두 동일하게 측정됨** (Z만 다를 뿐)

→ Scale은 항상 1.0. 매칭은 **6DoF만 풀면 됨**.

#### 어떻게 절대 mm를 측정하나? (Triangulation)

```
   카메라 ●     ● 프로젝터
          \   /
   알려진  \ / 알려진
   거리    X   각도
  (baseline) \
              \
               🎯 객체 표면
```

핵심 원리는 **삼각측량**이다. 사람이 두 눈으로 거리를 가늠하는 것과 같은 원리(stereoscopic vision):

1. 프로젝터가 **알려진 패턴**(보통 격자 줄무늬 또는 코드화된 빛)을 객체에 투사.
2. 객체 표면에 비친 패턴이 카메라의 **어느 픽셀**에 잡히는지 측정.
3. **카메라-프로젝터 거리(baseline)** + **카메라 시야각** + **픽셀 위치**가 사전에 calibrate되어 있으므로 → 삼각측량으로 그 표면점까지의 거리를 계산.

단순화한 수식:
```
Z = (baseline × focal_length) / disparity
```

모든 값이 mm/픽셀 단위로 calibrate되어 있어 결과도 mm 단위로 나온다. Zivid는 공장 출고 시 이 calibration이 이미 정교하게 되어 있고, SDK가 그 값을 사용해 `xyz` 데이터를 mm로 제공한다.

#### 본 시스템 매칭이 이걸 활용하는 방식

```
Model (CAD)              Scene (Zivid)
같은 mm 단위              같은 mm 단위
↓                         ↓
점쌍 거리 ||p1-p2||      점쌍 거리 ||q1-q2||
   ↓                         ↓
   ↓── 직접 비교 가능 ──↓
        (단위가 같으니까)
```

| 매칭 단계 | mm 단위가 어떻게 쓰이나 |
|---|---|
| FPFH descriptor | 점쌍 거리 (mm) + 각도가 입력 |
| PPF | 4D 특징 중 거리 (mm)를 양자화해서 해시 키 생성 |
| RANSAC distance threshold | `voxel * 1.5` = mm 단위 임계값 |
| ICP correspondence | mm 단위 거리로 inlier 판단 |
| RMSE | mm 단위 정밀도 척도 |
| Hand-eye calibration | 모든 잔차/일관성 metric이 mm 단위 |

진단 로그에서 본 값들이 다 mm 단위인 이유가 이것이다:
```
ICP RMSE = 1.081mm    ← 실제 거리, 의미 있는 단위
model diag = 194.8mm  ← CAD 실제 크기
일관성 오차 mean = 0.196mm  ← 캘리브레이션 품질
```

매칭이 찾는 변환 행렬 **T**는 **회전(3) + 평행이동(3) = 6DoF**:

```
T = [ R  t ]    R: 회전 행렬 (3x3, 단위 무차원)
    [ 0  1 ]    t: 평행이동 (mm 단위 3-vector)
```

**T에 scale 항이 없음** = 변환이 객체 크기를 바꾸지 못함 = CAD 그대로의 크기로 scene과 매칭됨. 이게 "딱 맞게 인식되는" 이유다.

#### 거리가 변하면 어떻게 동작하는가?

예를 들어 차단기를 카메라에서 500mm 거리에 두든 1000mm에 두든:

- **2D 픽셀 크기는 절반으로 줄어들지만**...
- **Zivid가 측정한 3D XYZ 좌표는 정확한 mm 위치 그대로** (Z만 다름).
- Model 차단기 196mm × scene 차단기 196mm = **1:1 매칭**.
- 매칭된 변환 T의 평행이동 부분(`t`)만 거리에 따라 달라짐.
- 회전 `R`과 fitness는 **거리에 영향 받지 않음**.

#### 만약 2D 카메라였다면?

본 시스템에서 Zivid를 일반 RGB 카메라로 바꾼다면 대안:

| 방식 | 동작 |
|---|---|
| **`solvePnP`** | 카메라 intrinsics + 2D 코너 + model 3D를 알면 6DoF 추정 가능. 노이즈에 민감. 본 코드의 [calibration.py:275](../calibration.py#L275) fallback이 이것 |
| **딥러닝 6DoF pose estimation** | PVN3D, FoundationPose, FFB6D 등. GPU + 학습 데이터 필요 |
| **스테레오 카메라** | 카메라 2개로 직접 깊이 계산 (Zivid 원리와 동일) |

3D 카메라 가격이 떨어지면서 산업용에서 점점 표준이 되고 있다. 트레이드오프: 가격 vs 정밀도 vs 시야각 vs 깊이 정확도.

#### 정리 — 본 시스템 정밀도의 근원

차단기 매칭이 1mm 수준 RMSE로 나오는 건 다음이 다 맞물려서 가능:

1. **Zivid가 mm 단위 절대 3D 측정** → scale 자유도 제거
2. **CAD도 mm 단위** → 1:1 직접 비교 가능
3. **Hand-eye calibration이 0.2mm 일관성** → 카메라↔로봇 매핑이 정확
4. **모든 알고리즘(FPFH/PPF/ICP)이 절대 단위 활용** → 임계값이 의미 있음

2D RGB 카메라만 있는 시나리오에서는 같은 정밀도 달성이 훨씬 어렵다. 본 시스템의 강력함의 절반 이상은 Zivid 같은 산업용 3D 카메라 덕분이다.

### 6.6 포즈 추정 방식 선택 (`auto` / `pointcloud` / `pnp` / `compare`)

지금까지 설명한 4.1 ~ 4.6 의 흐름은 **3D 직접 매칭(Kabsch SVD)** 이 메인이고 `solvePnP` 가 fallback. 그런데 어느 게 정답인지는 **카메라에 따라 다르다**:

| 카메라 깊이 정밀도 | RGB intrinsics 품질 | 권장 방식 |
|---|---|---|
| 높음 (Zivid) | 보통 | **`pointcloud`** (3D 직접 매칭) |
| 낮음 (RealSense D415) | 양호 (공장 calibration) | **`pnp`** (solvePnP) |
| 잘 모름 | 잘 모름 | **`compare`** (둘 다 시도 후 일관성 비교) |

[`compute_hand_eye`](../calibration.py) 에 `pose_method` 인자가 있어 강제 선택 가능:

```python
T = compute_hand_eye(data_dir, ..., pose_method="pnp")     # solvePnP 강제 (RealSense 등)
T = compute_hand_eye(data_dir, ..., pose_method="pointcloud")  # 3D 직접 매칭 강제
T = compute_hand_eye(data_dir, ..., pose_method="auto")    # 기존 자동 (포인트클라우드 우선)
```

**비교 모드** 는 같은 데이터로 두 방법을 각각 풀고 일관성 metric 을 비교 (UI 데이터 수집 탭의 "포즈 추정: compare" 옵션):

```python
res_pc  = compute_hand_eye(..., pose_method="pointcloud", return_metric=True)
res_pnp = compute_hand_eye(..., pose_method="pnp",        return_metric=True)
# res_*["metric_mean"] = 각 포즈에서 체커보드 위치 분산 (mm)
# 더 작은 쪽이 더 일관성 좋음 → 그 결과 채택
```

결과 다이얼로그에 두 방법의 metric 이 같이 나오고, **차이의 크기로 신뢰도 진단**:
- 차이 < 0.5 mm: 두 방법 모두 신뢰 가능 (카메라 깊이/intrinsics 모두 양호)
- 차이 0.5 – 2 mm: 보통 (한쪽이 약간 더 정밀)
- 차이 > 2 mm: 한쪽이 부정확 — 카메라 종류와 맞춰 선택해야 함

이 비교 모드는 **새 카메라 환경에서 어느 방식이 본 시스템에 적합한지 객관적으로 결정**하는 도구. 한 번 비교한 결과로 평소 사용할 `pose_method` 를 결정하면 됨.

> ⚠ 이 비교는 **in-sample 일관성**(학습 포즈 자신으로 잰 값)으로 고르므로 7.1절의 한계를 그대로 갖는다. 두 소스를 빠진 포즈로 교차 평가하고 계통 오차 여부까지 판정하려면 [7장](#7-새-방식-v2--xy-공동-정밀화와-빠진-포즈-검증)의 `tools/handeye_calib.py` 를 쓴다.

---

## 7. 새 방식 (v2) — X·Y 공동 정밀화와 "빠진 포즈" 검증

4장의 방식(이하 **legacy**)은 지금도 GUI 의 "캘리브레이션 실행" 이 쓰는 방식이고 그대로 남아 있다. v2 는 같은 데이터로 더 정직한 숫자를 내기 위해 만든 새 계산 경로다. 구현은 순수 모듈 [handeye_v2.py](../handeye_v2.py)(Qt 무의존), 실행은 명령줄 도구 [tools/handeye_calib.py](../tools/handeye_calib.py) 다. GUI 에는 아직 붙이지 않았다 — 계산량(포즈를 하나씩 빼고 다시 푸는 검증 + bootstrap)이 수십 초라 UI 스레드에서 돌리면 화면이 멈춘다([troubleshooting.md](troubleshooting.md) 4.5).

### 7.1 왜 바꿨나 — legacy 의 숫자가 낙관적인 세 가지 이유

1. **자기 자신으로 채점한다.** legacy 의 "일관성 오차"(4.4절)는 X 를 푼 바로 그 포즈들로 잰다. 시험 문제를 미리 보고 푼 뒤 같은 문제로 채점하는 것과 같다. 실제 정확도는 **풀 때 안 쓴 포즈**에서 얼마나 맞는지로 재야 한다.
2. **그 점수로 포즈를 골라낸다.** greedy 제거(4.6절)는 점수를 나쁘게 만드는 포즈를 버린다. 점수는 당연히 좋아지지만, 버려진 포즈가 정말 나쁜 데이터였는지 아니면 X 의 약점을 드러내던 정상 데이터였는지 구분하지 못한다. 실측(7.12절): Zivid 세션의 legacy 0.147 mm 는 33개 중 **16개만** 남긴 값이고, 같은 X 를 전체 포즈로 다시 재면 0.346 mm 다.
3. **관측을 한 번 요약한 뒤 맞춘다.** legacy 는 포즈마다 보드 자세 B_i 를 먼저 구하고(PnP 또는 Kabsch) 그 B_i 들을 맞춘다. 그런데 B_i 는 방향마다 정확도가 다르다 — 예컨대 PnP 는 카메라 광축(깊이) 방향이 옆 방향보다 훨씬 부정확하다. B_i 로 요약하면 이 정보가 사라지고 모든 방향이 같은 무게로 섞인다. v2 는 **원시 관측**(코너 픽셀, 코너 3D 점)에 직접 맞춰서, 정확한 방향은 강하게, 부정확한 방향은 약하게 반영된다.

### 7.2 모델 — 코너 하나가 카메라에 어떻게 찍히는가

새 표기 (2.3절의 `T_a2b` 대신 "a←b" 로 읽는다: b 좌표를 a 좌표로 바꾸는 변환):

| 기호 | 뜻 (eye-to-hand — 이 프로젝트 두 세션 모두) |
|---|---|
| A_i | base←TCP — 로봇 포즈 (`tcp_to_homogeneous`, 변경 없음) |
| **X** | base←cam — **우리가 구하려는 것** (`calibration_result.json` 의 행렬과 같은 의미) |
| **Y** | TCP←board — 보드가 툴 끝에 어떻게 붙어 있는가 (같이 푼다) |
| p_k | 보드 좌표계의 k번째 코너 (0, 25, 50 … mm) |
| u_ik | i번째 이미지에서 검출한 k번째 코너의 픽셀 (subpixel) |
| q_ik | 그 픽셀에서 point cloud 로 읽은 코너 3D 점 (카메라 좌표) |

코너 p_k 가 카메라 좌표로 어디 있는지를 **좌표계 사슬**로 따라가면 된다:

```
p_k (보드 좌표) ──Y──▶ TCP 좌표 ──A_i──▶ base 좌표 ──X⁻¹──▶ 카메라 좌표
                P_ik = X⁻¹ · A_i · Y · p_k
```

X 는 cam→base 라서 base→cam 으로 가려면 역행렬 X⁻¹ 을 쓴다. 보드 자세로 쓰면 B_i = X⁻¹·A_i·Y 이고, 이 식을 Y 에 대해 풀면 Y = A_i⁻¹·X·B_i — "모든 포즈에서 Y 는 같은 값이어야 한다" 가 바로 legacy 의 일관성 조건(4.4절)이다. v2 는 Y 를 **미지수로 같이 푼다**.

eye-in-hand(카메라가 툴에, 보드가 작업대에)는 사슬이 p_k → base(Y = base←board) → TCP(A_i⁻¹) → 카메라(X⁻¹ = cam←TCP) 라서 P_ik = X⁻¹·A_i⁻¹·Y·p_k. 두 경우를 **M_i = A_i (eye-to-hand) / A_i⁻¹ (eye-in-hand)** 로 묶으면 식 하나 P_ik = X⁻¹·M_i·Y·p_k 로 처리된다 — [handeye_v2.py:306](../handeye_v2.py#L306) `model_M`, 예측은 [handeye_v2.py:506](../handeye_v2.py#L506) `Problem.predict`.

### 7.3 관측 소스 세 가지 — "무엇과 비교해서 맞출 것인가"

예측 P_ik 를 실제 관측과 비교하는 방법이 셋이다. 이 차이가 각 방식의 성격을 정한다.

**① pnp (2D 재투영 오차, px)** — P_ik 를 카메라 렌즈 모델로 사진 위 픽셀로 투영해 검출 코너 u_ik 와의 차이를 잰다. 핀홀 투영 x = X/Z, y = Y/Z 에 렌즈 왜곡(반경 k1·k2·k3, 접선 p1·p2)을 더하고 u = fx·x' + cx 로 픽셀이 된다 — OpenCV `projectPoints` 와 같은 식을 numpy 로 벡터화했다([handeye_v2.py:212](../handeye_v2.py#L212), 같은지 테스트로 확인). 카메라 내부 파라미터 K·dist 를 **믿는** 방식이다.

**② depth (3D 점 오차, mm)** — point cloud 에서 읽은 q_ik 와 P_ik 의 차이 q_ik − P_ik 를 잰다. 3D 카메라의 **깊이 측정을 믿는** 방식이다.
- *bilinear 보간* ([handeye_v2.py:236](../handeye_v2.py#L236)): 코너는 소수점 픽셀(예: 312.37, 205.81)에 있다. legacy 는 반올림한 픽셀 주변 7×7 평균을 썼는데, 그러면 최대 0.5 px 어긋난 곳의 값을 읽는다. v2 는 둘러싼 4픽셀을 거리 비율로 섞는다: q = (1−wx)(1−wy)·p₀₀ + wx(1−wy)·p₁₀ + (1−wx)wy·p₀₁ + wx·wy·p₁₁ (wx, wy = 소수 부분). 4픽셀 중 하나라도 NaN(깊이 측정 실패)이면 그 코너는 NaN 으로 두고 잔차에서 뺀다 — 반쪽 데이터로 섞으면 깊이 경계에서 엉뚱한 값이 나온다.
- *depth_plane* (옵션, [handeye_v2.py:271](../handeye_v2.py#L271)): 체커보드의 흑백 경계에서는 깊이가 튀기 쉽다. 보드 영역(코너들의 볼록 껍질 안) 점들에 **RANSAC**(무작위로 3점을 골라 평면을 세우고, 그 평면에 가까운 점이 가장 많은 것을 채택하기를 반복 — 튀는 점에 끌려가지 않는다)으로 평면을 맞추고 q 를 그 평면에 수직으로 내린다. 임계 거리(`--plane-thresh`)는 카메라 노이즈에 맞춰야 한다: Zivid 1 mm 에서 인라이어 100%, RealSense 는 1 mm 로는 49% 뿐이라 4 mm 가 맞았다(7.12절).

**③ hybrid** — ①과 ②를 함께 최소화한다. 문제는 단위가 다르다는 것: px 와 mm 를 그냥 더하면 "사과 3개 + 배 2개" 처럼 의미가 없고, 숫자가 큰 쪽이 결과를 지배한다. 그래서 각 잔차를 **그 소스의 전형적인 노이즈 크기 σ 로 나눠** "노이즈의 몇 배인가" 라는 같은 척도로 바꾼 뒤 더한다. σ 는 ①·② 를 각각 풀었을 때 남는 잔차의 성분별 RMS 로 추정한다([handeye_v2.py:981](../handeye_v2.py#L981) `estimate_sigmas`). 실측 σ: Zivid 0.77 px / 0.32 mm, RealSense 0.37 px / 1.61 mm — RealSense 깊이가 Zivid 보다 5배 시끄럽다는 게 숫자로 보인다.

### 7.4 사전 품질 필터 — hand-eye 결과와 무관한 기준만

[handeye_v2.py:386](../handeye_v2.py#L386) `load_session`. legacy 의 greedy 와 달리 **X 를 풀기 전에, X 와 상관없는 기준으로만** 이미지를 뺀다 — 그래야 "결과가 마음에 안 드는 포즈를 버리는" 순환이 생기지 않는다.

| 기준 | 기본값 | 이유 |
|---|---|---|
| 코너 검출 실패/부분 검출 | — | 대응 관계가 없다 |
| PnP 재투영 RMS > 3 × 전체 중앙값 | `--pnp-rms-factor 3` | 흐림·반사로 코너 자체가 부정확한 이미지 |
| point cloud 코너 결측 > 20% | `--max-nan-ratio 0.2` | 깊이 정보가 부족한 이미지 |

제외 집합은 **모든 소스에 공통** 이다 — 소스마다 다른 이미지로 풀면 비교가 공정하지 않다. 제외 목록과 사유는 로그와 결과 파일(`result.json` 의 `excluded`)에 남는다.

### 7.5 초기값 — OpenCV 솔버 5종

[handeye_v2.py:543](../handeye_v2.py#L543) `initial_candidates`. 정밀화(7.6)는 출발점이 필요하다. 4.2절의 `cv2.calibrateHandEye` 5종(TSAI, PARK, HORAUD, ANDREFF, DANIILIDIS)으로 X 후보 5개를 만들고, 각 X 마다 Y 를 7.2절의 식 Y = M_i⁻¹·X·B_i 로 포즈마다 하나씩 구해 **평균**한다.

회전행렬은 그냥 원소별로 평균하면 회전행렬이 아니게 된다(직교성이 깨짐). 그래서 **chordal mean** — 회전행렬들의 합 S 를 SVD 분해(S = U·Σ·Vᵀ)해서 U·Vᵀ 를 쓴다. 이것이 합 S 에 가장 가까운 회전행렬이다(4.1(d) Kabsch 와 같은 원리, det = −1 이면 마지막 축을 뒤집어 거울상을 막는다). 이동은 그냥 산술 평균. ANDREFF 처럼 직교가 아닌 회전을 내놓는 솔버 출력도 같은 방법으로 가장 가까운 회전으로 보정한다([handeye_v2.py:187](../handeye_v2.py#L187)).

### 7.6 정밀화 — X 와 Y 를 함께, 튀는 값에 강하게

[handeye_v2.py:532](../handeye_v2.py#L532) `Problem.refine`.

- **파라미터 12개**: X 와 Y 각각 회전 3 + 이동 3. 회전은 초기 회전 R₀ 기준의 **국소 회전벡터** δ (R = R₀·exp(δ)) 로 둔다. 회전벡터는 "축 방향 × 각도" 라서 각도가 180° 근처면 표현이 뒤집히는 특이점이 있는데, 이 프로젝트의 X 는 카메라가 아래를 보므로 회전각이 **약 180°** 다. 국소 표현은 항상 0 근처에서 움직여 그 문제가 없다.
- **`least_squares(method="trf", loss="huber")`**: 잔차 제곱합을 최소화하되, **Huber 손실**은 잔차가 f_scale 보다 작으면 제곱, 크면 선형으로 센다. 제곱은 큰 잔차를 과하게 벌하므로(10배 크면 100배 영향) 튀는 관측 하나가 해를 끌고 간다 — Huber 는 큰 잔차의 영향을 선형(10배 → 10배)으로 줄인다. f_scale 기본: 2D 1.0 px, 3D 0.5 mm, hybrid 1.345 (σ 로 나눈 무차원 잔차에 대한 표준 Huber 상수 — 노이즈가 정규분포일 때 효율 95%). K·dist 는 고정이다.
- **multi-start**: 초기값 5개에서 각각 정밀화하고 **목적함수(cost)가 가장 작은 해**를 고른다. 5개 결과 X 끼리의 최대 차이가 0.01 mm / 0.001° 이내면 "수렴" — 출발점과 무관하게 같은 답에 도착했다는 뜻이다. 실측 두 세션 모두 차이가 10⁻⁶ mm 수준이었다.

### 7.7 Leave-one-out (LOO) — 빠진 포즈로만 채점

[handeye_v2.py:676](../handeye_v2.py#L676). 포즈 i 를 **빼고** 4~6절 전체(초기값 5개 + 정밀화)를 다시 돌려 X̂, Ŷ 를 얻은 뒤, **빠진 포즈 i** 에서 예측이 얼마나 맞는지 잰다. 이걸 모든 포즈에 반복한다. 각 fold 는 i 를 본 적이 없으므로 이것이 "새 데이터에서의 정확도" 추정이다.

- **2D 지표 (px)**: ‖projectPoints(X̂⁻¹·M_i·Ŷ·p_k) − u_ik‖
- **3D 지표 (mm)**: ‖q_ik − X̂⁻¹·M_i·Ŷ·p_k‖. 강체 변환은 거리를 보존하므로 이 크기는 base 좌표계 오차 크기와 같다. 카메라 **광축(Z) 성분**과 **옆(XY) 성분**도 따로 낸다 — 깊이 방향 오차인지 옆 방향 오차인지 구분하려고.
- ⚠ **3D 지표에는 그 포즈의 깊이 측정 노이즈가 섞여 있다.** 비교 대상 q_ik 자체가 노이즈를 가지므로, 완벽한 X 라도 0 이 안 나온다. RealSense(성분 σ 1.6 mm)는 노이즈만으로 3D 오차 ≈ 1.6·√3 ≈ 2.8 mm 가 나온다 — 그래서 RealSense 의 LOO 3D 2.9 mm 는 대부분 측정 노이즈다. **X 자체의 불확도는 7.8 bootstrap 이 더 직접적**이다. (depth_plane 을 켜면 평가용 q 도 평면 투영본이라 노이즈가 줄어든 값으로 채점된다 — 켠 결과와 끈 결과의 3D 지표를 직접 비교하지 말 것.)
- 포즈별 오차가 **중앙값 + 3·MAD**(MAD = 중앙값으로부터의 절대편차의 중앙값 — 표준편차보다 튀는 값에 둔감한 흩어짐 척도)를 넘으면 **표시만** 한다. 자동 제거는 하지 않는다 — 7.1의 2번 문제를 다시 만들지 않으려고.
- 결과: `loo_per_pose.csv`(포즈별), 통계(RMS, 중앙값, 95백분위, 최대).

### 7.8 테스트셋 · bootstrap · learning curve

- **테스트셋** (`--test-poses 3,7,12`): 지정한 포즈는 정밀화·선택·LOO 에 **전혀** 쓰지 않고, 마지막에 최종 X, Y 로 7.7과 같은 지표만 잰다. 데이터를 새로 찍기 어려울 때 쓰는 "봉인된 시험지".
- **최종 X, Y** 는 (테스트셋을 뺀) 전체 포즈로 푼 해다. LOO fold 의 해는 평가에만 쓰고 저장하지 않는다.
- **bootstrap** ([handeye_v2.py:746](../handeye_v2.py#L746), 기본 300회): 포즈 N개에서 **복원추출**(같은 포즈가 여러 번 뽑힐 수 있게)로 N개를 다시 뽑아 풀기를 반복한다. "포즈를 다르게 찍었다면 X 가 얼마나 달라졌을까" 를 데이터만으로 흉내 내는 방법이다. 결과의 흩어짐이 X 의 불확도 — 이동 1σ(축별·합), 회전 1σ, 95% 구간. 각 회차는 최종 해에서 출발하는 단일 정밀화라 빠르다.
- **learning curve** (`--learning-curve`): 포즈 n개만 무작위로 골라 풀고 나머지로 평가하기를 20번 반복해 n 별 평균·표준편차를 그린다(`learning_curve.png`). 곡선이 아직 내려가고 있으면 **포즈를 더 찍으면 좋아진다**, 평평하면 포즈 수가 아니라 다른 것(카메라 정확도, 포즈 다양성)이 한계라는 뜻이다.

- **OpenCV 기준선** (`--opencv-baseline`, [handeye_v2.py:712](../handeye_v2.py#L712) `opencv_baseline_loo`): "v2 의 정밀화가 실제로 얼마나 보태는가" 를 재는 비교 기준. 7.5절의 OpenCV `calibrateHandEye` 5종 결과를 **정밀화 없이 그대로** 써서, v2 와 똑같은 LOO(같은 포즈, 같은 평가 데이터)로 채점한다. 솔버는 X 만 주므로, 예측에 필요한 Y 는 7.5절과 같은 chordal mean 으로 붙인다. 보드 포즈 B_i 의 출처는 pnp(solvePnP)와 depth(Kabsch) 두 가지다 — hybrid 는 B 가 pnp 와 같아 기준선이 따로 없다.
  - v2 는 바로 이 값들을 초기값으로 받아 정밀화하므로, **기준선과 v2 의 차이 = 정밀화(7.6절)의 몫**이다.
  - 리포트의 "v2 와 비교" 표는 5종 중 **결과를 보고 고른 최선**을 기준선으로 쓴다. 실제로는 어느 솔버가 좋을지 미리 알 수 없으므로 기준선에 유리한 선택이고, 그래서 개선 폭은 **보수적인 값**이다. (OpenCV 기본값인 TSAI 하나와 비교하면 훨씬 큰 숫자가 나오지만 — RealSense 3D 49.8 mm — 그건 과장이다.)
  - 각 소스는 자기 지표(pnp → 2D, depth → 3D)를 줄이도록 풀므로, 표에서 그 지표를 굵게 표시한다.

### 7.9 진단 — 결과를 믿어도 되는지 보는 숫자들

- **포즈 다양성** ([handeye_v2.py:807](../handeye_v2.py#L807)): hand-eye 는 포즈 **사이의 움직임**에서 X 를 푼다(2.3절 AX=XB). 그래서 로봇 포즈 쌍마다 상대 회전각을 재 분포(최소/중앙/최대)와 30° 미만 쌍 비율을 낸다. 회전축 다양성은 상대 회전축 단위벡터들의 산포 행렬 고유값(합 1, 이상적이면 1/3씩)으로 본다 — 한 값이 0 에 가까우면 그 축 둘레로는 거의 안 돌린 것이고, X 의 일부가 관측되지 않는다. 포즈 10개 미만, 중앙값 30° 미만, 최소 고유값 0.05 미만이면 경고한다. **두 세션 모두 중앙값이 30° 미만(25°, 18°)** 이었다 — 다음에 데이터를 찍을 때 손목을 더 크게 돌릴 것.
- **K 와 point cloud 정합** ([handeye_v2.py:951](../handeye_v2.py#L951)): 코너 3D 점 q 를 K·dist 로 투영하면 원래 코너 픽셀 u 에 떨어져야 한다(q 를 거기서 읽었으므로). 어긋나면 2D 모델과 point cloud 가 서로 다른 카메라를 말하고 있다는 뜻 — **Zivid 세션은 중앙값 1.9 px 어긋난다**. RealSense 는 XYZ 를 컬러 K 로 역투영해 만들기 때문에 0 이다(대신 깊이(Z)만이 2D 와 독립인 정보다).
- **PnP vs depth 보드 포즈** ([handeye_v2.py:849](../handeye_v2.py#L849)): 같은 이미지에서 두 방법으로 구한 보드 자세의 차이(depth − pnp). 이동은 **보드 중심** 기준이다 — 보드 원점은 모서리 코너라, 회전이 조금만 달라도 지렛대처럼 이동 차이가 부풀려지기 때문.
- **ΔZ–Z 회귀**: 깊이에 스케일 오차 s 가 있으면(모든 깊이가 (1+s) 배) depth 로 구한 보드 중심도 (1+s) 배 멀어져 ΔZ = s·Z 가 된다. 그래서 ΔZ 를 거리 Z 에 대해 직선 a·Z + b 로 맞추면 **기울기 a = 스케일 오차**, 절편 b = 거리와 무관한 오프셋이다. 합성 데이터에 0.2% 를 넣으면 기울기 0.23±0.09% 로 잡힌다(테스트). 단 R²(직선이 설명하는 비율)가 0 에 가까우면 기울기는 의미가 약하다 — 실측 두 세션은 Z 범위가 좁아(100~200 mm) R² ≈ 0 이었다.
- **point cloud 치수 정확도** ([handeye_v2.py:890](../handeye_v2.py#L890)): 인접 코너 3D 거리 평균 ÷ 공칭 25 mm − 1. ⚠ 이 값은 **깊이 노이즈 때문에 위로 치우친다**: 두 코너의 노이즈 차이 δ 가 있으면 거리가 √(L² + δ²) ≈ L + δ²/(2L) 로 항상 늘어난다(제곱은 음수가 안 되므로). 기대 치우침 = E[δ²]/(2L²) = 2σ²/(2L²) — RealSense(σ≈1.6 mm), L = 25 mm 면 +0.41%. 그래서 같은 행/열의 **양 끝 코너 거리**(175 mm, 125 mm)로도 잰다. 같은 노이즈에서 치우침이 (25/L)² 배, 즉 1/49·1/25 로 줄어든다. 실측 RealSense: 인접 +0.68% / 양 끝 +0.43%, Zivid: +0.10% / +0.09% — Zivid 는 두 값이 같아 노이즈 영향이 없고, RealSense 는 차이의 대부분이 노이즈다.
- **in-sample 지표**: 학습 포즈 자신에 대한 잔차와 legacy 의 일관성 지표(같은 X 로 재계산) — legacy 숫자와 나란히 놓고 보려는 용도다. 판정에는 쓰지 않는다.

### 7.10 판정 — 데이터만으로 결론을 내릴 수 있는가

[handeye_v2.py:1001](../handeye_v2.py#L1001) `verdict`. LOO 결과로 **[학습 소스 × 평가 지표]** 교차 표를 만든다(`cross_eval.csv`).

- 한 소스가 2D·3D 지표 **모두** 가장 좋으면 → 그 소스를 추천.
- pnp 는 2D 에서만, depth 는 3D 에서만 이기면 → **"2D 모델과 depth 사이에 계통 오차가 있어 보드 데이터만으로는 판정할 수 없고, 물리 검증이 필요하다."** 각 소스가 "자기 잣대" 에서만 이긴다는 건, 두 잣대(렌즈 모델 K 와 깊이 측정)가 서로 다른 세계를 말하고 있다는 뜻이다. 어느 잣대가 맞는지는 보드 데이터 안에 답이 없다 — 로봇 끝을 실제 점에 갖다 대 보는 **물리 검증**(5.1절 검증 탭)으로만 가린다.
- 그 밖(hybrid 가 한쪽만 이기는 등) → 명확한 우위 없음, 물리 검증 권장.
- **모든 소스의 LOO 가 상식선을 넘으면** → 위 판정을 덮어쓰고 **"결과를 쓰지 말 것, 모드부터 확인"** 으로 바꾼다([handeye_v2.py:1054](../handeye_v2.py#L1054) `check_mode_suspect`). 상식선은 LOO 3D RMS 10 mm / 2D RMS 10 px(`HandEyeConfig.sane_loo_mm/px`, CLI `--max-loo-mm/--max-loo-px`)다.
  - **왜 10 인가**: 7.12절 실측에서 가장 나쁜 값이 RealSense 3D 4.8 mm, Zivid 2D 2.7 px 였다. 그 약 2배로 잡아 정상 데이터는 걸리지 않게 했다. 반면 모드(eye_to_hand / eye_in_hand)를 반대로 주면 모델 식 M_i = A_i 와 A_i⁻¹ 이 뒤바뀌어(7.2절) 어떤 X·Y 로도 관측을 설명할 수 없다. 그래서 오차가 수십 mm(가상 세션에서 57~90 mm)로 뛴다. 두 경우 사이에 한 자릿수 이상 간격이 있어 경계를 잡기 쉽다.
  - **왜 "모든" 소스인가**: 한 소스만 나쁘면 그 소스의 관측 문제(예: depth 노이즈)일 수 있다. 하지만 2D 와 3D 라는 서로 독립인 관측이 함께 수십 mm 를 내면, 문제는 소스와 무관한 입력(모드, 보드 크기, `tcp.json`)에 있다.
  - **왜 수렴 여부로는 부족한가**: 모드가 틀려도 hybrid 처럼 multi-start(7.5절)가 '수렴'으로 나올 수 있다. 여러 초기값이 **같은 틀린 답**으로 모일 수 있어서다. 수렴은 "답이 하나로 모였다"는 뜻일 뿐 "맞다"는 뜻이 아니다.

최종으로 쓸 소스는 사람이 정한다: `--final-source` 를 주지 않으면 `calibration_result.json` 을 건드리지 않고 판정만 보여준다.

`--final-source` 를 줘도 다음 중 하나면 **저장을 거부**하고 종료 코드 1 로 끝난다([handeye_v2.py:1070](../handeye_v2.py#L1070) `save_blockers`, [tools/handeye_calib.py:332](../tools/handeye_calib.py#L332)). 저장된 X 는 모든 탭이 로봇 목표 계산에 바로 쓰므로, 틀린 입력에서 나온 결과가 '✅ 저장' 으로 끝나면 안 되기 때문이다.
- 그 소스의 multi-start 가 미수렴
- 그 소스의 LOO 2D 또는 3D RMS 가 상식선 초과
- `--no-loo` 로 LOO 를 돌리지 않아 검증할 수 없음

정말 필요하면 `--force` 로 저장할 수 있다(경고를 출력한다).

**모드 자동 결정의 함정**: `--mode` 를 생략하면(`auto`) 세션의 기존 `calibration_result.json` 에 적힌 mode 를 쓴다. 그런데 GUI 는 legacy 캘리브레이션을 돌려야 이 파일을 만든다. 그래서 데이터만 모은 새 세션에는 근거가 없고, 실제 설치와 무관하게 eye_to_hand 로 계산된다. 이때 CLI 는 시작할 때와 `report.md` 에 경고를 남긴다([tools/handeye_calib.py:108](../tools/handeye_calib.py#L108) `_resolve_mode`). 결과 파일의 `config.mode_origin` 에도 출처(`arg` / `file` / `default`)가 남는다. 새 세션에서는 `--mode` 를 직접 주는 게 안전하다.

#### 7.10.1 최종 소스 고르는 법 — 앱이 실제로 쓰는 데이터 쪽 지표를 본다

**"각자 자기 잣대에서 1등" 은 근거가 아니다.** pnp 는 2D 오차(px)를 줄이도록 풀었으니 2D 지표에서, depth 는 3D 오차(mm)를 줄이도록 풀었으니 3D 지표에서 이기는 게 당연하다. 그래서 "가장 작은 숫자가 있는 칸" 이 아니라 **앱이 실행 중에 쓰는 데이터 쪽 지표**를 기준으로 삼는다.

**이 앱의 기준은 LOO 3D RMS(mm)다.** 모든 탭이 로봇 목표를 픽셀이 아니라 point cloud 의 3D 좌표로 정한다 — point cloud XYZ 를 `CalibrationContext.cam_to_base` 로 base 좌표로 바꿔 로봇을 보낸다(빈 픽킹 [bin_picking_tab.py:2459](../bin_picking_tab.py#L2459), 검증 탭 [main.py:1048](../main.py#L1048)·[main.py:1100](../main.py#L1100), 표면 추적 [surface_tracking_tab.py:901](../surface_tracking_tab.py#L901)). LOO 3D 는 "풀 때 안 쓴 포즈에서, point cloud 로 본 점을 base 로 바꿨을 때 로봇이 아는 위치와 얼마나 어긋나는가" 이므로 픽킹 오차와 같은 종류의 숫자다.

point cloud 자체에 계통 오차(예: RealSense 스케일 +0.4%, Zivid 의 K 와 point cloud 1.9 px 어긋남)가 있으면 이 선택이 더 중요해진다. depth 로 푼 X 는 그 오차가 낀 point cloud 를 로봇 위치에 맞췄으므로 **작업 영역 안에서는** 오차를 일부 흡수한다. pnp 로 푼 X 는 렌즈 모델에는 맞지만, 실행 중엔 오차가 낀 point cloud 를 그대로 받는다. (흡수는 캘리브레이션 포즈가 덮은 거리 범위 안에서만 통한다 — 스케일 오차는 거리에 비례하므로 그 밖에서는 다시 커진다. 카메라 설정·필터를 바꾸면 다시 캘리브레이션한다.)

보는 순서:

| 순서 | 볼 것 | 뜻 |
|---|---|---|
| 1 | **LOO 3D RMS** | 가장 작은 소스가 1순위 후보 |
| 2 | **bootstrap 이동 1σ** (7.8절) | 포즈를 다시 뽑아 풀어도 X 가 얼마나 흔들리나. 작을수록 안정 |
| 3 | **후보 간 X 차이 vs σ** | 차이가 σ 보다 훨씬 크면 어느 소스를 고르느냐가 결과를 실제로 바꾼다 → 물리 검증 필수 |
| 4 | **물리 검증** | 최종 판정 (아래) |

보지 말 것:
- **legacy "일관성" 수치** — 풀 때 쓴 포즈로 잰 값이라 낙관적이다(7.1절).
- **2D px 지표** — 이 앱은 목표 위치를 픽셀로 잡지 않는다. (2D 오버레이와 3D 를 동시에 맞춰야 하는 기능이 생기면 hybrid 를 고려한다.)
- **LOO 3D 의 절댓값을 픽킹 오차로 읽기** — 평가 점 자체의 depth 노이즈가 섞여 있다(RealSense 2.9 mm 는 대부분 노이즈). 소스끼리의 **차이**만 비교한다.
- **depth_plane 결과를 끈 결과와 숫자로 비교하기** — 평가용 q 도 평면 투영본이라 기준이 다르다(7.7절). 물리 검증의 추가 후보로만 쓴다.

7.12절 실측에 적용하면:
- **Zivid**: LOO 3D(depth 0.575 < hybrid 0.682 < pnp 1.059 mm)와 σ(depth 0.60 < pnp 0.87 mm) 모두 depth 가 1등 → **depth**. pnp 와의 X 차이 2.06 mm 는 σ 의 약 3배라 실재하지만 작다.
- **RealSense**: LOO 3D 는 depth 가 1등(2.87 mm)인데 σ 는 pnp 가 가장 작다(0.67 vs 1.95 mm) — 엇갈린다. 하지만 두 X 의 차이 10.6 mm 가 σ 보다 5배 이상 크므로, pnp 의 안정성은 "일관되게 약 1 cm 틀리는" 안정일 수 있다. LOO 3D 는 흔들림과 치우침을 함께 반영하므로 **depth 를 잠정 1순위**로 두고 물리 검증으로 확정한다.

**물리 검증 절차** (후보마다 반복):
1. `python tools/handeye_calib.py --session <세션> --final-source depth` 로 저장(처음 한 번만 원래 파일이 `.legacy.json` 으로 백업된다).
2. 검증 탭(5.1절)에서 그 파일을 로드한다.
3. 체커보드를 **로봇이 아니라 작업대 위에** 놓고 캡처 → 타겟 계산 → 저속 이동.
4. 조그로 툴 끝을 0번 코너에 정확히 맞추고, 그때의 TCP 와 계산된 타겟의 차이를 기록한다.
5. 보드를 3~5곳(가운데·가장자리·높이 다르게)에 놓고 반복한다 — 스케일 오차는 거리에 따라 커진다.
6. `--final-source pnp`(필요하면 depth_plane)로 다시 저장해 같은 위치에서 반복하고, 차이가 작은 쪽을 채택한다.

보드를 작업대에 놓는 이유: 로봇에 단 보드 데이터는 X 와 Y(보드 장착 위치)를 함께 추정하므로, 포즈의 회전 다양성이 작으면(7.9절) 두 오차가 서로를 메울 수 있다. 작업대 위 보드에 툴 끝을 대는 방식은 Y 와 무관하게 X 만 잰다. 툴(TCP) 설정 오차는 두 후보에 똑같이 들어가므로 비교에는 영향이 없다.

### 7.11 실행 방법과 출력

```bash
# 세 소스 비교 + LOO + bootstrap 300 (Zivid 33장 기준 약 45초)
python tools/handeye_calib.py --session data/session_20260521_110209

# legacy 와 나란히 (legacy 도 포즈를 하나씩 빼고 다시 풀어 같은 지표로 채점)
python tools/handeye_calib.py --session data/session_20260521_110209 --method both

# OpenCV calibrateHandEye 단독(정밀화 없음)과 같은 LOO 로 비교 (7.8절)
python tools/handeye_calib.py --session data/session_20260521_110209 --opencv-baseline

# 쓸 소스를 정했으면 저장 — 기존 파일은 calibration_result.legacy.json 으로 백업
python tools/handeye_calib.py --session data/session_20260521_110209 --final-source depth
```

옵션: `--source pnp|depth|hybrid` (하나만), `--depth-plane --plane-thresh 4`, `--test-poses 3,7`, `--bootstrap N`, `--learning-curve`, `--opencv-baseline` (LOO 가 필요해 `--no-loo` 와 같이 못 씀), `--mode eye_to_hand|eye_in_hand` (기본은 기존 결과 파일의 mode, 없으면 eye_to_hand + 경고 — 7.10절), `--board 8x6 --square 25`, `--max-loo-mm 10 --max-loo-px 10` (상식선), `--force` (저장 거부를 무시하고 저장 — 7.10절).

출력 (`<세션>/handeye_v2/`): `result.json`(소스별 X, Y 4×4, 선택된 초기 솔버, 수렴 여부, in-sample, LOO 통계, bootstrap, 제외 이미지, 진단), `loo_per_pose.csv`, `cross_eval.csv`, `report.md`, `--method both` 면 `legacy_comparison.csv`, `--learning-curve` 면 `learning_curve.csv/png`, `--opencv-baseline` 이면 `opencv_baseline.csv`(소스×솔버별 LOO 2D/3D) + `report.md` 의 "OpenCV 기준선 대비" 절.

**호환**: `--final-source` 로 저장한 `calibration_result.json` 은 기존 키(`transformation_matrix` = X, `tcp_format`, `mode`)를 그대로 두고 `method`·`source`·`Y`·`loo` 키만 추가한다. 앱의 `CalibrationContext.load` 는 기존 두 키만 읽으므로 모든 탭이 그대로 동작한다.

**legacy 비교의 공정성**: legacy 는 Y 를 풀지 않으므로, 평가용 Y 는 legacy 가 최종 채택한 포즈들로 7.5절과 같은 chordal mean 을 낸다([tools/handeye_calib.py:109](../tools/handeye_calib.py#L109) `run_legacy`). 평가 데이터(u, q)는 v2 와 같다. legacy 의 데이터 로드와 풀이는 이를 위해 `load_legacy_observations` / `solve_hand_eye_legacy` 로 나눴다(동작 동일 — 두 세션 6개 조합에서 결과 행렬이 비트 단위로 같음을 확인).

**속도 메모**: 이 계산은 (N,4,4) 같은 아주 작은 행렬 연산의 반복이라, OpenBLAS 가 코어 수(48)만큼 스레드를 띄우면 동기화 비용만 커진다. 계산 함수는 BLAS 스레드를 1개로 제한해 돈다([handeye_v2.py:59](../handeye_v2.py#L59)) — 같은 테스트가 3.9 s → 2.1 s, CPU 사용량 2분 22초 → 2초.

### 7.12 실측 결과 (2026-12-06, 기본 설정)

**legacy vs v2** — LOO 는 둘 다 "빠진 포즈" 로 같은 평가 데이터를 써서 잰 값:

| 세션 | 방식 | 자기 일관성 mm (사용 포즈) | LOO 2D RMS px | LOO 3D RMS mm |
|---|---|---|---|---|
| Zivid (33장) | legacy-pointcloud | **0.147** (16/33) | 2.735 | 0.660 |
| | legacy-pnp | 0.164 (16/33) | 1.410 | 0.987 |
| | v2-depth | (전체로 0.331) | 2.266 | **0.575** |
| | v2-pnp | (전체로 0.496) | **1.204** | 1.059 |
| | v2-hybrid | (전체로 0.471) | 1.459 | 0.682 |
| RealSense (30장 학습, 7장 제외) | legacy-pointcloud | 0.938 (18/37) | 2.019 | 3.326 |
| | legacy-pnp | 0.964 (18/37) | 0.840 | 4.813 |
| | v2-depth | (전체로 2.773) | 1.381 | **2.868** |
| | v2-pnp | (전체로 2.636) | **0.564** | 4.378 |
| | v2-hybrid | (전체로 2.577) | 0.680 | 3.735 |

읽는 법:
- **같은 소스끼리는 v2 가 자기 지표에서 모두 낫다** — depth 는 3D 에서(0.660→0.575, 3.33→2.87 mm), pnp 는 2D 에서(1.41→1.20, 0.84→0.56 px). legacy 가 포즈를 절반이나 버리고도 빠진 포즈 예측은 더 나빴다.
- legacy 의 0.147 mm 는 실제 정확도가 아니다. 빠진 포즈로 재면 0.66 mm 다.
- **두 세션 모두 판정은 "계통 오차 — 물리 검증 필요"**: depth 는 3D, pnp 는 2D 에서만 이긴다.
  - Zivid: K 가 point cloud 와 1.9 px 어긋나는 것(7.9절)과 일치한다. Zivid 는 point cloud 가 본래의 정밀 측정이고 2D 내부 파라미터는 근사값이라 depth 쪽이 유력하지만, 확정은 물리 검증으로 한다. depth 와 pnp 의 X 차이는 2.06 mm / 0.22°.
  - RealSense: **pnp 와 depth 의 X 가 10.6 mm / 0.87° 차이** 난다. bootstrap 1σ(pnp 0.67 mm, depth 1.95 mm)보다 훨씬 커서 우연이 아니다. 어느 쪽이 맞는지는 데이터로 알 수 없다 — 검증 탭으로 실제 점을 찍어 봐야 한다.
- **bootstrap 이동 1σ**: Zivid depth 0.60 mm / pnp 0.87 mm, RealSense depth 1.95 mm / pnp 0.67 mm.
- **learning curve** (Zivid): 세 소스 모두 포즈 15~20개 이후 평평하다(depth 3D 0.75 mm@6장 → 0.58 mm@18장 → 0.57 mm@30장). 포즈를 더 찍는 것보다 **포즈 다양성**(상대 회전 중앙값 18° → 30° 이상)과 2D/3D 계통 오차 해소가 다음 개선 지점이다.
- **OpenCV 기준선 대비** (`--opencv-baseline`, 7.8절 — 기준선은 5종 중 사후 선택한 최선이라 보수적 비교):

  | 세션 | 소스 · 지표 | OpenCV 최선 (솔버) | v2 | 변화 |
  |---|---|---|---|---|
  | Zivid | pnp · **2D** | 2.367 px (TSAI) | 1.204 px | **−49%** |
  | | depth · **3D** | 0.688 mm (HORAUD) | 0.575 mm | **−16%** |
  | RealSense | pnp · **2D** | 3.021 px (PARK) | 0.564 px | **−81%** |
  | | depth · **3D** | 4.818 mm (PARK) | 2.868 mm | **−40%** |

  정밀화의 몫은 노이즈가 크고 포즈 일부가 걸러진 RealSense 에서 더 크다 — 솔버는 보드 포즈 B_i 를 한 장씩 요약한 값만 보지만, 정밀화는 코너 하나하나의 원시 관측을 Huber 손실로 본다. 솔버 간 편차도 크다(RealSense TSAI 3D 49.8 mm, ANDREFF 20.6 mm) — 솔버 하나만 믿으면 위험하다는 7.5절 multi-start 의 근거이기도 하다.
- **depth_plane**: Zivid(임계 1 mm) 인라이어 100%, depth LOO 3D 0.575→0.428 mm. RealSense 는 임계 1 mm 면 인라이어 49% 로 오히려 나빠지고, 4 mm 면 96% 에 2.87→2.51 mm. (7.7절 주의대로 평가용 q 도 평면 투영본이라 이 감소분 일부는 평가 기준이 덜 시끄러워진 효과다.)

---

## 8. 참고 자료

- Tsai, R. Y. & Lenz, R. K. (1989). *A new technique for fully autonomous and efficient 3D robotics hand/eye calibration*. IEEE Trans. Robotics and Automation.
- Park, F. C. & Martin, B. J. (1994). *Robot sensor calibration: solving AX = XB on the Euclidean group*. IEEE Trans. Robotics and Automation.
- OpenCV docs: `cv2.calibrateHandEye` — https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- Zivid SDK docs: 포인트 클라우드 / `experimental.calibration.intrinsics`
- Geng, J. (2011). *Structured-light 3D surface imaging: a tutorial*. Advances in Optics and Photonics — 3D 카메라 측정 원리
- Hartley, R. & Zisserman, A. (2003). *Multiple View Geometry in Computer Vision* — 원근 모호성과 깊이 추정의 표준 교과서
- Dornaika, F. & Horaud, R. (1998). *Simultaneous robot-world and hand-eye calibration*. IEEE Trans. Robotics and Automation — X 와 Y 를 함께 푸는 문제(7장)
- Huber, P. J. (1964). *Robust estimation of a location parameter*. Annals of Mathematical Statistics — Huber 손실(7.6)
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap* — bootstrap 불확도(7.8)
