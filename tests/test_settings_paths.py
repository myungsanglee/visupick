"""settings_paths.py 테스트 — 설정 파일 위치와 예전 위치(앱 폴더 맨 위)에서의 이전."""

from pathlib import Path

import settings_paths as sp


def test_constants_point_into_settings_folder():
    assert sp.SETTINGS_DIR.name == "settings"
    assert {sp.TEACH_POSES, sp.GRASP_CONFIG, sp.BIN_BOX} == {"teach_poses.json", "grasp_config.json", "bin_box.json"}


def test_creates_folder_and_returns_new_path(tmp_path):
    sdir, legacy = tmp_path / "settings", tmp_path
    p = sp.settings_path("bin_box.json", sdir, legacy)
    assert Path(p) == sdir / "bin_box.json"
    assert sdir.is_dir()
    assert not Path(p).exists()  # 파일은 앱이 저장할 때 만든다


def test_moves_legacy_file(tmp_path):
    sdir, legacy = tmp_path / "settings", tmp_path
    (legacy / "teach_poses.json").write_text('{"home_pose": 1}')
    p = sp.settings_path("teach_poses.json", sdir, legacy)
    assert Path(p) == sdir / "teach_poses.json"
    assert Path(p).read_text() == '{"home_pose": 1}'  # 티칭 값이 그대로 살아 있어야 한다
    assert not (legacy / "teach_poses.json").exists()


def test_both_exist_keeps_new_and_leaves_old(tmp_path):
    sdir, legacy = tmp_path / "settings", tmp_path
    sdir.mkdir()
    (sdir / "grasp_config.json").write_text("new")
    (legacy / "grasp_config.json").write_text("old")
    p = sp.settings_path("grasp_config.json", sdir, legacy)
    assert Path(p).read_text() == "new"
    assert (legacy / "grasp_config.json").read_text() == "old"  # 지우지 않는다


def test_move_failure_falls_back_to_legacy(tmp_path, monkeypatch):
    sdir, legacy = tmp_path / "settings", tmp_path
    (legacy / "bin_box.json").write_text("x")

    def boom(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(sp.shutil, "move", boom)
    p = sp.settings_path("bin_box.json", sdir, legacy)
    assert Path(p) == legacy / "bin_box.json"  # 값을 잃지 않도록 예전 자리를 계속 쓴다


def test_defaults_follow_module_variables(tmp_path, monkeypatch):
    """기본 폴더는 호출 시점의 모듈 변수를 따른다 — conftest 가 이걸로 실제 파일을 보호한다."""
    monkeypatch.setattr(sp, "SETTINGS_DIR", tmp_path / "s")
    monkeypatch.setattr(sp, "APP_DIR", tmp_path / "old")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "bin_box.json").write_text("y")
    assert Path(sp.settings_path("bin_box.json")) == tmp_path / "s" / "bin_box.json"
    assert (tmp_path / "s" / "bin_box.json").read_text() == "y"
