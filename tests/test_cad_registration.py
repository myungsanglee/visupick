"""cad_registration.py 테스트 — 합성 장면으로 정합/자세 변환 검증.

멀티 인스턴스 정합(느린 편, ~수 초)과 자세→TCP 변환의 수학적 성질을 확인한다.
"""

import numpy as np
import open3d as o3d
import pytest

import cad_registration as cr


def box_model(w=30.0, d=20.0, h=10.0, n=2000):
    mesh = o3d.geometry.TriangleMesh.create_box(w, d, h)
    return mesh.sample_points_uniformly(n)


class TestMultiInstance:
    def test_two_instances_found(self):
        model = box_model()
        pts = np.asarray(model.points)
        scene = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([pts, pts + [100.0, 50.0, 0.0]])))
        res, log = cr.cad_match_multi_instance(scene, model, voxel_size=3.0, max_instances=3, fitness_threshold=0.5)
        assert len(res) == 2
        for r in res:
            assert r["fitness"] > 0.9
        # 각 인스턴스의 **물체 중심**이 심어 둔 두 상자 중심과 하나씩 맞아야 한다.
        # 변환 행렬의 이동값(T[:3, 3] = 모델 원점 = 상자 모서리)으로 비교하면 안 된다 —
        # 상자는 Z축 180° 회전 대칭이라 돌아간 자세도 똑같이 맞는 정답인데, 그때 모서리
        # 위치는 반대편으로 가서 이동값이 (30, 20, 0) 만큼 달라진다. 예전 테스트는 이 경우를
        # 실패로 판정해 60회 중 1~2회 무작위로 실패했다 (RANSAC 이 어느 자세를 고를지는 무작위).
        center = pts.mean(axis=0)
        found = sorted((r["transformation"][:3, :3] @ center + r["transformation"][:3, 3]).tolist() for r in res)
        expected = sorted([center.tolist(), (center + [100.0, 50.0, 0.0]).tolist()])
        assert np.allclose(found, expected, atol=3.0)

    def test_empty_scene(self):
        model = box_model()
        scene = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.random.rand(200, 3) * 5.0))
        res, log = cr.cad_match_multi_instance(scene, model, voxel_size=3.0, max_instances=2, fitness_threshold=0.9)
        assert len(res) == 0


class TestObjectPoseToTcp:
    def test_identity_calib_position(self):
        """항등 캘리브레이션이면 TCP 위치 = 객체 위치."""
        T = np.eye(4)
        T[:3, 3] = [10.0, 20.0, 30.0]
        tcp = cr.object_pose_to_tcp(T, np.eye(4), "eye_to_hand", None)
        assert (tcp["x"], tcp["y"], tcp["z"]) == pytest.approx((10.0, 20.0, 30.0))

    def test_calib_translation_applied(self):
        T_obj = np.eye(4)
        T_calib = np.eye(4)
        T_calib[:3, 3] = [500.0, 0.0, 0.0]
        tcp = cr.object_pose_to_tcp(T_obj, T_calib, "eye_to_hand", None)
        assert tcp["x"] == pytest.approx(500.0)

    def test_grasp_offset_in_object_frame(self):
        """grasp offset 은 객체 좌표계 기준으로 적용돼야 한다."""
        T_obj = np.eye(4)
        tcp0 = cr.object_pose_to_tcp(T_obj, np.eye(4), "eye_to_hand", None)
        tcp1 = cr.object_pose_to_tcp(T_obj, np.eye(4), "eye_to_hand", None, grasp_offset_xyz=(5.0, 0.0, 0.0))
        assert abs((tcp1["x"] - tcp0["x"])) == pytest.approx(5.0, abs=1e-6)


class TestSuggestRotation:
    def test_flat_surface_tool_down(self):
        """수평 표면(법선 +Z)이면 Tool +Z 가 아래를 봐야 한다 (C≈180)."""
        abc = cr.suggest_rotation_from_normal(np.array([0.0, 0.0, 1.0]), "Z", False)
        assert abc is not None
        from calibration import tcp_to_homogeneous

        R = tcp_to_homogeneous({"x": 0, "y": 0, "z": 0, "a": abc[0], "b": abc[1], "c": abc[2]})[:3, :3]
        assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-6)


class TestLoadCadModel:
    """모듈 추출 때 Path import 누락으로 호출 시점에 NameError 가 났던 회귀 방지.
    (import 검증으로는 안 잡힘 — 함수 본문에서만 쓰는 이름이라 실제 호출이 필요)"""

    def test_load_stl(self, tmp_path):
        mesh = o3d.geometry.TriangleMesh.create_box(30, 20, 10)
        mesh.compute_vertex_normals()
        p = str(tmp_path / "box.stl")
        o3d.io.write_triangle_mesh(p, mesh)
        pcd, loaded_mesh = cr.load_cad_model(p, n_sample_points=1500)
        assert pcd is not None and len(pcd.points) == 1500
        assert loaded_mesh is not None

    def test_missing_file_returns_none(self):
        assert cr.load_cad_model("/no/such/file.stl") is None
