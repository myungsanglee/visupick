"""
Hand-Eye Calibration GUI
PySide6 기반 데이터 수집 및 캘리브레이션 검증 프로그램
"""

import os
import sys
import json
import shutil
import logging
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QGroupBox,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QInputDialog,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QTabWidget,
    QScrollArea,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut, QKeySequence

import settings_paths
from kuka_robot import KUKARobot
from base_camera import BaseCamera
from camera_factory import create_camera, list_available_camera_names, get_settings_file_filter
from image_view import ZoomableImageLabel
from vision_tab_mixin import VisionTabMixin
from robot_control_mixin import RobotControlMixin
from bin_picking_tab import BinPickingTab
from cad_matching_tab import CADMatchingTab
from surface_tracking_tab import SurfaceTrackingTab
from calibration import (
    CalibrationContext,
    compute_hand_eye,
    save_calibration_result,
    estimate_normal_at_pixel,
    compute_approach_pose,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class ImageViewerMixin:
    """이미지 표시용 공통 로직.
    `ZoomableImageLabel` 사용 — 휠 줌, 우클릭 드래그 팬, 우더블클릭 리셋."""

    def _init_image_viewer(self):
        self.image_label = ZoomableImageLabel()

    def _display_image(self, image: np.ndarray):
        # ZoomableImageLabel 은 BGR 을 받고 내부에서 표시 시점에 RGB 변환한다.
        self.image_label.set_image(image)

    def _refresh_image(self):
        # 베이스가 resizeEvent 에서 자동 처리하지만, 탭 전환 등 외부 트리거용 호환 메서드.
        self.image_label._refresh()


class DataCollectionTab(QWidget, ImageViewerMixin):
    """탭 1: 데이터 수집 + 캘리브레이션 실행"""

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window

        self.pose_count = 0
        self.current_frame = None
        self.current_image = None
        self.current_tcp = None
        self.session_dir = None

        self._init_image_viewer()
        self._init_ui()
        # 세션 폴더는 사용자가 명시적으로 "새 세션 시작" 또는
        # "기존 세션 불러오기" 누를 때만 만든다 (자동 생성 X)

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # 세션 폴더 표시 + 로드 + 새 세션
        session_row = QHBoxLayout()
        session_row.addWidget(QLabel("세션:"))
        self.session_label = QLabel("(세션 미선택 - 새 세션 시작 또는 기존 세션 불러오기)")
        self.session_label.setStyleSheet("font-family: monospace; color: #777;")
        session_row.addWidget(self.session_label)
        session_row.addStretch()
        self.btn_load_session = QPushButton("기존 세션 불러오기")
        self.btn_load_session.clicked.connect(self._load_session)
        session_row.addWidget(self.btn_load_session)
        self.btn_new_session = QPushButton("새 세션 시작")
        self.btn_new_session.clicked.connect(self._new_session)
        session_row.addWidget(self.btn_new_session)
        layout.addLayout(session_row)

        splitter = QSplitter(Qt.Horizontal)

        # 왼쪽: 이미지
        image_widget = QWidget()
        image_layout = QVBoxLayout(image_widget)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.addWidget(self.image_label, stretch=1)
        self.checkerboard_status = QLabel("")
        self.checkerboard_status.setAlignment(Qt.AlignCenter)
        image_layout.addWidget(self.checkerboard_status)
        splitter.addWidget(image_widget)

        # 오른쪽: 정보
        info_widget = QWidget()
        info_layout = QVBoxLayout(info_widget)

        # TCP 정보
        tcp_group = QGroupBox("현재 TCP 위치")
        tcp_layout = QVBoxLayout(tcp_group)
        self.tcp_labels = {}
        for axis in ["X", "Y", "Z", "A", "B", "C"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{axis}:"))
            label = QLabel("---")
            label.setStyleSheet("font-family: monospace; font-size: 14px;")
            self.tcp_labels[axis] = label
            row.addWidget(label)
            row.addStretch()
            tcp_layout.addLayout(row)
        info_layout.addWidget(tcp_group)

        # 캘리브레이션 설정
        cal_group = QGroupBox("캘리브레이션 설정")
        cal_layout = QVBoxLayout(cal_group)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("모드:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Eye-to-Hand", "Eye-in-Hand"])
        mode_row.addWidget(self.mode_combo)
        mode_row.addSpacing(15)
        mode_row.addWidget(QLabel("포즈 추정:"))
        self.pose_method_combo = QComboBox()
        self.pose_method_combo.addItems(
            [
                "auto (포인트클라우드 우선, 없으면 PnP)",
                "compare (두 방법 비교)",
                "pointcloud (3D 직접 매칭 강제)",
                "pnp (solvePnP 강제 — RealSense 같은 저정밀 깊이용)",
            ]
        )
        self.pose_method_combo.setToolTip(
            "체커보드 자세 추정 방식.\n"
            "auto: Zivid 같은 정밀 깊이 카메라에 적합.\n"
            "compare: 두 방법 모두 계산해 일관성 metric 비교 (진단용, 시간 2배).\n"
            "pointcloud/pnp: 강제 — 디버그/실험용."
        )
        mode_row.addWidget(self.pose_method_combo)
        cal_layout.addLayout(mode_row)

        board_row = QHBoxLayout()
        board_row.addWidget(QLabel("체커보드 크기:"))
        self.board_w = QSpinBox()
        self.board_w.setRange(2, 20)
        self.board_w.setValue(8)
        board_row.addWidget(self.board_w)
        board_row.addWidget(QLabel("x"))
        self.board_h = QSpinBox()
        self.board_h.setRange(2, 20)
        self.board_h.setValue(6)
        board_row.addWidget(self.board_h)
        cal_layout.addLayout(board_row)

        square_row = QHBoxLayout()
        square_row.addWidget(QLabel("칸 크기 (mm):"))
        self.square_size = QDoubleSpinBox()
        self.square_size.setRange(1.0, 200.0)
        self.square_size.setValue(25.0)
        self.square_size.setDecimals(1)
        square_row.addWidget(self.square_size)
        cal_layout.addLayout(square_row)

        info_layout.addWidget(cal_group)

        # 포즈 테이블
        pose_group = QGroupBox("수집된 포즈")
        pose_layout = QVBoxLayout(pose_group)
        self.pose_table = QTableWidget(0, 8)
        self.pose_table.setHorizontalHeaderLabels(["#", "X", "Y", "Z", "A", "B", "C", ""])
        self.pose_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.pose_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Fixed)
        self.pose_table.setColumnWidth(7, 34)
        self.pose_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.pose_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.pose_table.setSelectionMode(QTableWidget.SingleSelection)
        self.pose_table.setToolTip("더블클릭: 저장된 이미지/체커보드 검출 결과 보기\nDelete 키 또는 ✕: 포즈 삭제")
        # 더블클릭 → 저장된 포즈 리뷰 (이미지 + 체커보드 검출 결과)
        self.pose_table.cellDoubleClicked.connect(self._review_pose)
        # Delete 키 → 선택된 포즈 삭제 (테이블에 포커스 있을 때만)
        sc_del = QShortcut(QKeySequence(Qt.Key_Delete), self.pose_table)
        sc_del.setContext(Qt.WidgetShortcut)
        sc_del.activated.connect(self._delete_selected_pose)
        pose_layout.addWidget(self.pose_table)

        self.pose_count_label = QLabel("수집된 포즈: 0")
        self.pose_count_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        pose_layout.addWidget(self.pose_count_label)
        info_layout.addWidget(pose_group)

        splitter.addWidget(info_widget)
        splitter.setSizes([850, 350])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

        # 액션 버튼
        btn_layout = QHBoxLayout()

        self.btn_capture = QPushButton("캡처 (C)")
        self.btn_capture.setMinimumHeight(50)
        self.btn_capture.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.btn_capture.clicked.connect(self._capture)
        btn_layout.addWidget(self.btn_capture)

        self.btn_save = QPushButton("저장 (S)")
        self.btn_save.setMinimumHeight(50)
        self.btn_save.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.btn_save.clicked.connect(self._save_pose)
        self.btn_save.setEnabled(False)
        btn_layout.addWidget(self.btn_save)

        # 탭 활성 시에만 동작하는 단축키
        sc_c = QShortcut(QKeySequence("C"), self)
        sc_c.setContext(Qt.WidgetWithChildrenShortcut)
        sc_c.activated.connect(self._capture)
        sc_s = QShortcut(QKeySequence("S"), self)
        sc_s.setContext(Qt.WidgetWithChildrenShortcut)
        sc_s.activated.connect(self._save_pose)

        self.btn_calibrate = QPushButton("캘리브레이션 실행")
        self.btn_calibrate.setMinimumHeight(50)
        self.btn_calibrate.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #4CAF50; color: white;")
        self.btn_calibrate.clicked.connect(self._run_calibration)
        btn_layout.addWidget(self.btn_calibrate)

        layout.addLayout(btn_layout)

    def _init_session(self, name: str):
        self.session_dir = Path("data") / name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.session_label.setText(str(self.session_dir))
        logger.info(f"세션 디렉토리: {self.session_dir}")

    def _new_session(self):
        """새 세션 시작 — 폴더명을 물어본 뒤 생성 (취소 시 기존 세션 유지)"""
        default_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        name, ok = QInputDialog.getText(
            self,
            "새 세션",
            "세션 폴더명 (data/ 아래에 생성):",
            text=default_name,
        )
        if not ok:
            return  # 취소 — 기존 세션/테이블 그대로 유지
        name = name.strip()
        if not name or any(c in name for c in '/\\:*?"<>|'):
            QMessageBox.warning(self, "오류", f"폴더명이 비었거나 사용할 수 없는 문자가 있습니다:\n{name}")
            return
        if (Path("data") / name).exists():
            QMessageBox.warning(
                self,
                "오류",
                f"data/{name} 폴더가 이미 있습니다.\n" "다른 이름을 쓰거나, 이어서 작업하려면 '기존 세션 불러오기'를 사용하세요.",
            )
            return

        self.pose_count = 0
        self.pose_table.setRowCount(0)
        self.pose_count_label.setText("수집된 포즈: 0")
        self.current_frame = None
        self.current_image = None
        self.btn_save.setEnabled(False)
        self._init_session(name)
        self.main.statusBar().showMessage(f"새 세션 시작: data/{name}")

    def _load_session(self):
        """기존 세션 폴더 로드 (pose_*/tcp.json 파일 스캔)"""
        path = QFileDialog.getExistingDirectory(
            self,
            "세션 폴더 선택",
            "data",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if not path:
            return

        session_path = Path(path)
        pose_dirs = sorted(session_path.glob("pose_*"))

        if not pose_dirs:
            QMessageBox.warning(self, "오류", "선택한 폴더에 pose_* 디렉토리가 없습니다")
            return

        # 테이블 초기화
        self.pose_table.setRowCount(0)
        self.session_dir = session_path
        self.session_label.setText(str(self.session_dir))

        loaded = 0
        for pose_dir in pose_dirs:
            tcp_file = pose_dir / "tcp.json"
            if not tcp_file.exists():
                continue
            try:
                with open(tcp_file) as f:
                    tcp_data = json.load(f)
                # 포즈 번호는 디렉토리명에서 추출 (pose_001 → 1)
                try:
                    pose_num = int(pose_dir.name.split("_")[-1])
                except ValueError:
                    pose_num = loaded + 1

                self._append_pose_row(pose_num, tcp_data)
                loaded += 1
            except Exception as e:
                logger.warning(f"포즈 로드 실패 ({pose_dir.name}): {e}")

        # pose_count는 가장 큰 번호로 설정 (다음 저장 시 이어서)
        max_num = 0
        for pose_dir in pose_dirs:
            try:
                num = int(pose_dir.name.split("_")[-1])
                if num > max_num:
                    max_num = num
            except ValueError:
                pass
        self.pose_count = max_num

        self.pose_count_label.setText(f"수집된 포즈: {loaded}")
        self.main.statusBar().showMessage(f"세션 로드 완료: {loaded}개 포즈 ({session_path.name})")
        logger.info(f"세션 로드: {session_path}, {loaded}개 포즈")

    def _append_pose_row(self, pose_num: int, tcp_data: dict):
        """테이블에 포즈 행 추가 (+ ✕ 삭제 버튼). 저장/세션 로드 공용."""
        row = self.pose_table.rowCount()
        self.pose_table.insertRow(row)
        self.pose_table.setItem(row, 0, QTableWidgetItem(str(pose_num)))
        for i, axis in enumerate(["x", "y", "z", "a", "b", "c"]):
            val = tcp_data.get(axis, 0)
            self.pose_table.setItem(row, i + 1, QTableWidgetItem(f"{val:.2f}"))
        btn = QPushButton("✕")
        btn.setToolTip(f"포즈 {pose_num} 삭제 (폴더 포함)")
        btn.setStyleSheet("color: #D32F2F; font-weight: bold; border: none;")
        # 삭제로 행 인덱스가 밀릴 수 있으므로 포즈 번호로 찾아서 삭제
        btn.clicked.connect(lambda _=False, n=pose_num: self._delete_pose_by_num(n))
        self.pose_table.setCellWidget(row, 7, btn)

    def _update_pose_count_label(self):
        self.pose_count_label.setText(f"수집된 포즈: {self.pose_table.rowCount()}")

    def _delete_selected_pose(self):
        """Delete 키: 현재 선택된 행의 포즈 삭제."""
        row = self.pose_table.currentRow()
        if row >= 0:
            self._delete_pose_at_row(row)

    def _delete_pose_by_num(self, pose_num: int):
        """✕ 버튼: 포즈 번호로 행을 찾아 삭제."""
        for row in range(self.pose_table.rowCount()):
            item = self.pose_table.item(row, 0)
            if item and item.text() == str(pose_num):
                self._delete_pose_at_row(row)
                return

    def _delete_pose_at_row(self, row: int):
        """확인 후 포즈 폴더(디스크)와 테이블 행을 함께 삭제."""
        item = self.pose_table.item(row, 0)
        if item is None or self.session_dir is None:
            return
        pose_num = int(item.text())
        pose_dir = self.session_dir / f"pose_{pose_num:03d}"
        reply = QMessageBox.question(
            self,
            "포즈 삭제",
            f"포즈 {pose_num} 을(를) 삭제할까요?\n\n{pose_dir}\n" "폴더와 저장된 파일(이미지/포인트클라우드)이 함께 삭제됩니다.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        if pose_dir.exists():
            shutil.rmtree(pose_dir, ignore_errors=True)
        self.pose_table.removeRow(row)
        self._update_pose_count_label()
        # pose_count(다음 저장 번호)는 줄이지 않는다 — 삭제된 번호를 재사용해
        # 남은 폴더와 새 데이터가 섞이는 사고 방지 (번호에 빈 구멍이 생겨도 무해)
        self.main.statusBar().showMessage(f"포즈 {pose_num} 삭제됨: {pose_dir}")
        logger.info(f"포즈 삭제: {pose_dir}")

    def _review_pose(self, row: int, _col: int):
        """포즈 더블클릭: 저장해뒀던 이미지 + 체커보드 검출 결과를 다시 보여준다.
        '캡처' 버튼을 누르면 평소처럼 실시간 카메라 화면으로 돌아간다."""
        item = self.pose_table.item(row, 0)
        if item is None or self.session_dir is None:
            return
        pose_num = int(item.text())
        img_path = self.session_dir / f"pose_{pose_num:03d}" / "image.png"
        if not img_path.exists():
            QMessageBox.warning(self, "오류", f"저장된 이미지가 없습니다:\n{img_path}")
            return
        image = cv2.imread(str(img_path))
        if image is None:
            QMessageBox.warning(self, "오류", f"이미지를 읽을 수 없습니다:\n{img_path}")
            return

        # 카메라 연결 없이도 동작 (BaseCamera.detect_checkerboard 는 OpenCV 전용 static)
        board_size = (self.board_w.value(), self.board_h.value())
        found, corners, overlay = BaseCamera.detect_checkerboard(image, board_size)
        self._display_image(overlay if found else image)
        if found:
            self.checkerboard_status.setText(f"[포즈 {pose_num} 리뷰] 체커보드 검출 성공 ({len(corners)} 코너)")
            self.checkerboard_status.setStyleSheet("color: #1565C0; font-weight: bold; font-size: 14px;")
        else:
            self.checkerboard_status.setText(f"[포즈 {pose_num} 리뷰] 체커보드 검출 실패")
            self.checkerboard_status.setStyleSheet("color: #E65100; font-weight: bold; font-size: 14px;")
        # 리뷰 중 저장 방지 — 새로 '캡처' 해야 저장 버튼이 다시 활성화됨
        self.btn_save.setEnabled(False)
        self.main.statusBar().showMessage(f"포즈 {pose_num} 리뷰 중 — '캡처'를 누르면 실시간 화면으로 돌아갑니다")

    def _update_tcp(self):
        if not self.main.robot:
            return
        tcp = self.main.robot.get_tcp_position()
        if tcp:
            self.current_tcp = tcp
            for axis in ["X", "Y", "Z", "A", "B", "C"]:
                val = tcp.get(axis.lower(), 0)
                self.tcp_labels[axis].setText(f"{val:.2f}")

    def _capture(self):
        if not self.main.camera or not self.main.camera.connected:
            QMessageBox.warning(self, "오류", "카메라가 연결되지 않았습니다")
            return
        if not self.main.camera.is_capture_ready:
            QMessageBox.warning(self, "오류", "카메라가 캡처 준비되지 않았습니다 (Zivid 는 YML 로드 필요)")
            return

        self.main.statusBar().showMessage("캡처 중...")
        QApplication.processEvents()

        frame = self.main.camera.capture()
        if frame is None:
            self.main.statusBar().showMessage("캡처 실패")
            return

        self.current_frame = frame
        image = self.main.camera.frame_to_2d_image(frame)
        if image is None:
            self.main.statusBar().showMessage("이미지 추출 실패")
            return
        self.current_image = image

        self._update_tcp()

        board_size = (self.board_w.value(), self.board_h.value())
        found, corners, overlay = self.main.camera.detect_checkerboard(image, board_size)

        if found:
            self.checkerboard_status.setText(f"체커보드 검출 성공 ({len(corners)} 코너)")
            self.checkerboard_status.setStyleSheet("color: green; font-weight: bold; font-size: 14px;")
            self.btn_save.setEnabled(True)
            display_image = overlay
        else:
            self.checkerboard_status.setText("체커보드 검출 실패")
            self.checkerboard_status.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self.btn_save.setEnabled(False)
            display_image = image

        self._display_image(display_image)
        self.main.statusBar().showMessage("캡처 완료")

    def _save_pose(self):
        if self.session_dir is None:
            QMessageBox.warning(self, "오류", "세션이 선택되지 않았습니다.\n'새 세션 시작' 또는 '기존 세션 불러오기' 버튼을 먼저 누르세요.")
            return
        if self.current_tcp is None or self.current_frame is None:
            QMessageBox.warning(self, "오류", "캡처를 먼저 수행하세요")
            return

        self.pose_count += 1
        pose_dir = self.session_dir / f"pose_{self.pose_count:03d}"
        pose_dir.mkdir(parents=True, exist_ok=True)

        tcp_data = {k: v for k, v in self.current_tcp.items() if k in ("x", "y", "z", "a", "b", "c")}
        with open(pose_dir / "tcp.json", "w") as f:
            json.dump(tcp_data, f, indent=2)

        cv2.imwrite(str(pose_dir / "image.png"), self.current_image)

        # 카메라 종류별 native 포인트 클라우드 저장 (Zivid: .zdf, RealSense: .ply)
        pc_ext = ".zdf" if "Zivid" in type(self.main.camera).__name__ else ".ply"
        self.main.camera.save_point_cloud(self.current_frame, str(pose_dir / f"pointcloud{pc_ext}"))
        xyz = self.main.camera.frame_to_point_cloud(self.current_frame)
        if xyz is not None:
            np.save(str(pose_dir / "pointcloud_xyz.npy"), xyz)

        intrinsics_file = self.session_dir / "intrinsics.json"
        if not intrinsics_file.exists():
            self._save_intrinsics(intrinsics_file)

        self._append_pose_row(self.pose_count, tcp_data)
        self._update_pose_count_label()
        self.btn_save.setEnabled(False)
        self.main.statusBar().showMessage(f"포즈 {self.pose_count} 저장 완료: {pose_dir}")
        logger.info(f"포즈 {self.pose_count} 저장: {pose_dir}")

    def _save_intrinsics(self, path: Path):
        data = self.main.camera.get_intrinsics()
        if data:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            logger.info(f"카메라 내부 파라미터 저장: {path}")

    def _run_calibration(self):
        if self.session_dir is None:
            QMessageBox.warning(self, "오류", "세션이 선택되지 않았습니다.\n'새 세션 시작' 또는 '기존 세션 불러오기' 버튼을 먼저 누르세요.")
            return
        if self.pose_count < 3:
            QMessageBox.warning(self, "오류", f"최소 3개의 포즈가 필요합니다 (현재: {self.pose_count})")
            return

        mode_text = self.mode_combo.currentText()
        mode = "eye_to_hand" if mode_text == "Eye-to-Hand" else "eye_in_hand"
        board_size = (self.board_w.value(), self.board_h.value())
        square_size = self.square_size.value()

        # 포즈 추정 방식 결정 (콤보 첫 단어가 키)
        method_text = self.pose_method_combo.currentText()
        method_key = method_text.split(" ", 1)[0]  # "auto" / "compare" / "pointcloud" / "pnp"

        self.main.statusBar().showMessage("캘리브레이션 계산 중...")
        QApplication.processEvents()

        if method_key == "compare":
            # 두 방법으로 각각 풀어 일관성 metric 비교
            res_pc = compute_hand_eye(
                str(self.session_dir),
                board_size=board_size,
                square_size=square_size,
                mode=mode,
                pose_method="pointcloud",
                return_metric=True,
            )
            res_pnp = compute_hand_eye(
                str(self.session_dir),
                board_size=board_size,
                square_size=square_size,
                mode=mode,
                pose_method="pnp",
                return_metric=True,
            )
            self._show_compare_result(res_pc, res_pnp, mode, mode_text)
        else:
            res = compute_hand_eye(
                str(self.session_dir),
                board_size=board_size,
                square_size=square_size,
                mode=mode,
                pose_method=method_key,
                return_metric=True,
            )
            T = res["T"] if res else None
            if T is not None:
                result_path = self.session_dir / "calibration_result.json"
                save_calibration_result(T, str(result_path), mode=mode)
                msg = "캘리브레이션 성공!\n\n"
                msg += f"모드: {mode_text}\n"
                msg += f"포즈 추정: {self._fmt_pose_method(method_key, res)}\n"
                msg += f"사용 포즈: {res['n_used']} / {res['n_total']}"
                if res.get("n_removed"):
                    rp = res.get("removed_poses") or []
                    shown = ", ".join(rp[:5]) + (f" 외 {len(rp) - 5}개" if len(rp) > 5 else "")
                    msg += f"   (outlier 제외 {res['n_removed']}개{': ' + shown if shown else ''})"
                msg += "\n\n"
                msg += self._fmt_metrics(res)
                msg += f"\n변환 행렬:\n{np.array2string(T, precision=4, suppress_small=True)}\n\n"
                msg += f"결과 저장: {result_path}"
                QMessageBox.information(self, "캘리브레이션 결과", msg)
                self.main.statusBar().showMessage("캘리브레이션 완료")
            else:
                QMessageBox.critical(self, "오류", "캘리브레이션 실패. 로그를 확인하세요.")
                self.main.statusBar().showMessage("캘리브레이션 실패")

    @staticmethod
    def _fmt_pose_method(method_key: str, res: dict) -> str:
        """체커보드 자세 추정 방식 표시. auto 면 **실제로 무엇을 썼는지**까지 보여준다."""
        counts = res.get("pose_method_counts") or {}
        label = {"pointcloud": "3D 직접 매칭(SVD)", "pnp": "solvePnP"}
        detail = ", ".join(f"{label.get(k, k)} {v}개" for k, v in sorted(counts.items()))
        if method_key == "auto":
            return f"auto → {detail}" if detail else "auto (사용 내역 없음)"
        return f"{method_key} ({detail})" if detail else method_key

    @staticmethod
    def _fmt_metrics(res: dict) -> str:
        """일관성 오차: 1차(OpenCV) → 비선형 정밀화 → outlier 제거 후 최종."""
        final = res.get("metric_mean")
        raw = res.get("metric_initial_raw")
        nlo = res.get("metric_initial")
        alg = res.get("algorithm") or "?"
        alg0 = res.get("algorithm_initial")
        out = f"Hand-eye 알고리즘: {alg}"
        if alg0 and alg0 not in alg:
            out += f"  (1차 선택: {alg0})"
        out += "\n\n일관성 오차 — 체커보드 위치가 포즈마다 얼마나 흩어지는가 (작을수록 좋음)\n"
        if raw is not None:
            out += f"  ① 1차 (OpenCV {alg0 or ''} 결과)     : {raw:.3f} mm\n"
        if nlo is not None:
            out += f"  ② 비선형 정밀화(NLO) 후        : {nlo:.3f} mm\n"
        if final is not None:
            out += f"  ③ 최종 (outlier 제거 후)       : {final:.3f} mm\n"
        if raw and final and raw > 1e-9:
            out += f"  → 개선: {raw:.3f} → {final:.3f} mm ({(1 - final / raw) * 100:.0f}% 감소)\n"
        return out

    def _show_compare_result(self, res_pc, res_pnp, mode, mode_text):
        """두 방법(3D direct, solvePnP) 결과 비교 다이얼로그 + 더 일관성 좋은 쪽 자동 저장."""
        lines = [f"포즈 추정 방식 비교 — 모드: {mode_text}\n"]

        def fmt(name, res):
            if res is None:
                return f"[{name}]  실패 (포즈 부족 또는 데이터 누락)"
            return f"[{name}]  일관성 mean = {res['metric_mean']:.3f} mm, " f"사용 포즈 {res['n_used']}/{res['n_total']}, alg={res['algorithm']}"

        lines.append(fmt("Pointcloud (3D 직접 매칭)", res_pc))
        lines.append(fmt("PnP        (solvePnP)     ", res_pnp))
        lines.append("")

        # 더 좋은 (metric 작은) 쪽 자동 채택. 한 쪽만 성공하면 그쪽으로.
        candidates = [(name, r) for name, r in [("pointcloud", res_pc), ("pnp", res_pnp)] if r is not None]
        if not candidates:
            lines.append("⛔ 두 방법 모두 실패. 데이터/intrinsics 를 확인하세요.")
            QMessageBox.critical(self, "캘리브레이션 비교 결과", "\n".join(lines))
            self.main.statusBar().showMessage("캘리브레이션 실패 (양쪽 모두)")
            return

        best_name, best_res = min(candidates, key=lambda x: x[1]["metric_mean"])
        T = best_res["T"]
        result_path = self.session_dir / "calibration_result.json"
        save_calibration_result(T, str(result_path), mode=mode)

        lines.append(f"✅ 더 일관성 좋은 결과: '{best_name}' → 채택해 저장")
        lines.append(f"   결과 파일: {result_path}\n")
        lines.append("변환 행렬:")
        lines.append(np.array2string(T, precision=4, suppress_small=True))

        # 두 결과 차이가 작으면 카메라 정밀도가 양쪽 다 충분, 크면 한쪽이 부정확
        if len(candidates) == 2:
            diff = abs(res_pc["metric_mean"] - res_pnp["metric_mean"])
            lines.append("")
            if diff < 0.5:
                lines.append(f"📌 두 방법 차이 = {diff:.3f} mm (작음). 카메라 깊이/intrinsics 모두 신뢰할 만함.")
            elif diff < 2.0:
                lines.append(f"📌 두 방법 차이 = {diff:.3f} mm (중간). 카메라 종류에 따라 한쪽이 더 정밀할 수 있음.")
            else:
                lines.append(f"⚠ 두 방법 차이 = {diff:.3f} mm (큼). 한쪽이 부정확 — " "Zivid 같으면 pointcloud, RealSense 같으면 pnp 가 신뢰도 ↑")

        QMessageBox.information(self, "캘리브레이션 비교 결과", "\n".join(lines))
        self.main.statusBar().showMessage(f"캘리브레이션 완료 (비교: '{best_name}' 채택)")


class VerificationTab(VisionTabMixin, RobotControlMixin, QWidget, ImageViewerMixin):
    """탭 2: 캘리브레이션 검증 (체커보드 0번 코너 → 로봇 타겟 위치 계산 → 그 위치로 이동)

    로봇 이동은 RobotControlMixin 공용이다 — 빈 픽킹 탭 '선택 위치로 이동'과 같은 함수
    (_execute_move)와 같은 안전장치(Z 한계, AUT 속도 상한, Space 비상정지, 모션 잠금)를 쓴다.
    이 탭이 정하는 것은 '어디로 가는가'(_move_target) 뿐이다.
    """

    # '이동 대상' 콤보 항목 (표시 이름, _verify_poses 키)
    MOVE_TARGET_ITEMS = (
        ("타겟 위치 (회전 유지)", "keep"),
        ("수직 접근 자세 (법선)", "normal"),
    )
    # 표면 위 여유(mm) 초기값 — 계산된 점은 체커보드 '표면'이라 그대로 가면 그리퍼가 판에 닿는다.
    HOVER_DEFAULT_MM = 10
    MOVE_NO_TARGET_MSG = "먼저 캡처한 뒤 '타겟 위치 계산'을 누르세요"

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window

        # T_calib/calib_mode 는 VisionTabMixin 프로퍼티 (main.calib 소유)
        self.corner_cam = None  # 체커보드 0번 코너의 카메라 좌표 (3D, mm)
        self.normal_cam = None  # 체커보드 평면 법선 (카메라 좌표계)
        self.current_tcp = None  # 현재 로봇 TCP
        # 이동 후보 자세 (base 좌표계, 여유 적용 전) — '타겟 위치 계산' 이 채우고 새 캡처가 비운다.
        # 키: "keep"(회전 유지) / "normal"(수직 접근, 법선을 못 구하면 없음)
        self._verify_poses = {}

        # RobotControlMixin 이 요구하는 상태 (robot_control_mixin.py 모듈 설명 참고).
        # 이 탭은 _move_target() 을 오버라이드하므로 target_pose 는 쓰지 않고, 시퀀스 큐도 없다.
        self.target_pose = None
        self.selected_idx = None
        self.user_queue = []
        self._current_mode = "?"

        self._init_image_viewer()
        self._init_ui()

        # 운전 모드 폴링 (AUT 면 _effective_speed 가 속도를 50% 로 제한 — 다른 로봇 탭과 동일)
        self._mode_timer = QTimer(self)
        self._mode_timer.timeout.connect(self._refresh_mode_display)
        self._mode_timer.start(2000)

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # 상단: 캘리브레이션 파일 + 설정
        top_row = QHBoxLayout()
        self.btn_load_calib = QPushButton("캘리브레이션 파일 (JSON)")
        self.btn_load_calib.clicked.connect(self._load_calibration)
        top_row.addWidget(self.btn_load_calib)
        self.calib_label = QLabel("미로드")
        top_row.addWidget(self.calib_label)
        self.calib_mode_label = QLabel("")
        self.calib_mode_label.setStyleSheet("font-weight: bold; color: #0066cc;")
        top_row.addWidget(self.calib_mode_label)
        top_row.addSpacing(20)

        top_row.addWidget(QLabel("체커보드:"))
        self.board_w = QSpinBox()
        self.board_w.setRange(2, 20)
        self.board_w.setValue(8)
        self.board_w.setFixedWidth(50)
        top_row.addWidget(self.board_w)
        top_row.addWidget(QLabel("x"))
        self.board_h = QSpinBox()
        self.board_h.setRange(2, 20)
        self.board_h.setValue(6)
        self.board_h.setFixedWidth(50)
        top_row.addWidget(self.board_h)

        top_row.addStretch()
        # 로봇 운전 모드 (T1/T2/AUT) — 색은 RobotControlMixin._refresh_mode_display 가 칠한다
        self.mode_label = QLabel("모드: ?")
        self.mode_label.setStyleSheet("padding: 4px 10px; font-weight: bold; background-color: #BDBDBD; color: white; border-radius: 3px;")
        top_row.addWidget(self.mode_label)
        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Horizontal)

        # 왼쪽: 이미지
        image_widget = QWidget()
        image_layout = QVBoxLayout(image_widget)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.addWidget(self.image_label, stretch=1)
        self.checkerboard_status = QLabel("")
        self.checkerboard_status.setAlignment(Qt.AlignCenter)
        image_layout.addWidget(self.checkerboard_status)
        splitter.addWidget(image_widget)

        # 오른쪽: 정보 (현재 TCP + 0번 코너 카메라 좌표 + 타겟 TCP)
        info_widget = QWidget()
        info_layout = QVBoxLayout(info_widget)

        # 현재 TCP
        cur_tcp_group = QGroupBox("현재 로봇 TCP")
        cur_tcp_layout = QVBoxLayout(cur_tcp_group)
        self.cur_tcp_labels = {}
        for axis in ["X", "Y", "Z", "A", "B", "C"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{axis}:"))
            lab = QLabel("---")
            lab.setStyleSheet("font-family: monospace; font-size: 14px;")
            self.cur_tcp_labels[axis] = lab
            row.addWidget(lab)
            row.addStretch()
            cur_tcp_layout.addLayout(row)
        info_layout.addWidget(cur_tcp_group)

        # 0번 코너 카메라 좌표
        corner_group = QGroupBox("체커보드 0번 코너 (카메라 좌표계)")
        corner_layout = QVBoxLayout(corner_group)
        self.corner_labels = {}
        for axis in ["X", "Y", "Z"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{axis}:"))
            lab = QLabel("---")
            lab.setStyleSheet("font-family: monospace; font-size: 14px;")
            self.corner_labels[axis] = lab
            row.addWidget(lab)
            row.addWidget(QLabel("mm"))
            row.addStretch()
            corner_layout.addLayout(row)
        info_layout.addWidget(corner_group)

        # 체커보드 평면 법선 (카메라 좌표계)
        normal_group = QGroupBox("체커보드 법선 (카메라 좌표계)")
        normal_layout = QVBoxLayout(normal_group)
        self.normal_labels = {}
        for axis in ["X", "Y", "Z"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"n{axis}:"))
            lab = QLabel("---")
            lab.setStyleSheet("font-family: monospace; font-size: 14px;")
            self.normal_labels[axis] = lab
            row.addWidget(lab)
            row.addStretch()
            normal_layout.addLayout(row)
        info_layout.addWidget(normal_group)

        # 타겟 TCP (회전 현재 유지)
        target_group = QGroupBox("로봇 타겟 위치 (회전은 현재 TCP 유지)")
        target_layout = QVBoxLayout(target_group)
        self.target_labels = {}
        for axis in ["X", "Y", "Z", "A", "B", "C"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{axis}:"))
            lab = QLabel("---")
            lab.setStyleSheet("font-family: monospace; font-size: 16px; font-weight: bold; color: #0066cc;")
            self.target_labels[axis] = lab
            row.addWidget(lab)
            row.addStretch()
            target_layout.addLayout(row)
        info_layout.addWidget(target_group)

        # 수직 접근 TCP (법선 방향)
        approach_group = QGroupBox("수직 접근 자세 (법선 방향)")
        approach_layout = QVBoxLayout(approach_group)
        self.approach_labels = {}
        for axis in ["X", "Y", "Z", "A", "B", "C"]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{axis}:"))
            lab = QLabel("---")
            lab.setStyleSheet("font-family: monospace; font-size: 16px; font-weight: bold; color: #cc6600;")
            self.approach_labels[axis] = lab
            row.addWidget(lab)
            row.addStretch()
            approach_layout.addLayout(row)
        info_layout.addWidget(approach_group)

        # 계산한 타겟으로 로봇 이동 (RobotControlMixin 공용 빌더 조립)
        info_layout.addWidget(self._build_verify_move_group())

        info_layout.addStretch()
        # 이동 그룹이 붙어 세로로 길어졌으므로 작은 화면에서도 잘리지 않게 스크롤로 감싼다
        info_scroll = QScrollArea()
        info_scroll.setWidget(info_widget)
        info_scroll.setWidgetResizable(True)
        info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        info_scroll.setMinimumWidth(360)
        splitter.addWidget(info_scroll)
        splitter.setSizes([850, 350])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        # stretch=1: 남는 세로 공간은 이미지/정보 영역이 갖는다 (안 주면 위쪽 줄의 모드 라벨이 늘어난다)
        layout.addWidget(splitter, stretch=1)

        # 액션 버튼
        btn_layout = QHBoxLayout()

        self.btn_capture = QPushButton("캡처 (C)")
        self.btn_capture.setMinimumHeight(50)
        self.btn_capture.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.btn_capture.clicked.connect(self._capture)
        btn_layout.addWidget(self.btn_capture)

        self.btn_compute = QPushButton("타겟 위치 계산")
        self.btn_compute.setMinimumHeight(50)
        self.btn_compute.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #4CAF50; color: white;")
        self.btn_compute.clicked.connect(self._compute_target)
        self.btn_compute.setEnabled(False)
        btn_layout.addWidget(self.btn_compute)

        # 타겟으로 이동 — 빈 픽킹 '선택 위치로 이동'과 같은 버튼·함수(RobotControlMixin).
        # 설정은 오른쪽 패널에 있지만 버튼은 여기 둔다: 캡처 → 계산 → 이동 순서가 한 줄에 보이고,
        # 오른쪽 패널을 스크롤하지 않아도 항상 눌 수 있다.
        self._build_move_button("타겟으로 이동")
        self.btn_move.setMinimumHeight(50)  # 같은 줄의 두 버튼과 높이 맞춤
        btn_layout.addWidget(self.btn_move)

        layout.addLayout(btn_layout)

        # 탭 활성 시에만 동작하는 단축키
        sc_c = QShortcut(QKeySequence("C"), self)
        sc_c.setContext(Qt.WidgetWithChildrenShortcut)
        sc_c.activated.connect(self._capture)

    def _build_verify_move_group(self) -> QGroupBox:
        """`로봇 이동` 그룹 — '타겟으로 이동'(아래 버튼 줄)의 설정과 Home·비상정지.

        설정 행(방식/속도/접근·철수/Z 최소)·Home 행·비상정지는 RobotControlMixin 공용 빌더를
        그대로 쓴다 (빈 픽킹 탭과 같은 배치·같은 동작). 진공·픽·놓기·시퀀스 큐는 체커보드
        검증에 필요 없어 넣지 않았다.
        """
        group = QGroupBox("로봇 이동 (타겟 확인)")
        layout = QVBoxLayout(group)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("이동 대상:"))
        self.move_target_combo = QComboBox()
        for text, key in self.MOVE_TARGET_ITEMS:
            self.move_target_combo.addItem(text, key)
        self.move_target_combo.setToolTip(
            "타겟 위치 (회전 유지): 손목 자세는 지금 그대로, 위치만 0번 코너로 — 처음 확인할 때 가장 안전\n"
            "수직 접근 자세 (법선): 그리퍼 축을 체커보드 면에 수직으로 세워서 — 빈 픽킹 '법선' 모드와 같은 계산"
        )
        target_row.addWidget(self.move_target_combo, stretch=1)
        layout.addLayout(target_row)

        hover_row = QHBoxLayout()
        hover_row.addWidget(QLabel("표면 위 여유(mm):"))
        self.hover_spin = QSpinBox()
        self.hover_spin.setRange(0, 200)
        self.hover_spin.setValue(self.HOVER_DEFAULT_MM)
        self.hover_spin.setFixedWidth(70)
        self.hover_spin.setToolTip(
            "계산된 점(체커보드 표면)에서 이만큼 물러난 곳에서 멈춘다.\n"
            "물러나는 방향 = Tool +Z 반대 (그리퍼가 다가가는 방향의 반대, 접근/철수와 같은 방향).\n"
            "캘리브레이션 오차로 그리퍼가 판을 누르는 것을 막고, 위에서 XY 정렬을 눈으로 확인하기 위함.\n"
            "0 이면 표면까지 간다."
        )
        hover_row.addWidget(self.hover_spin)
        hover_row.addStretch()
        layout.addLayout(hover_row)

        self._build_move_settings_rows(layout)
        layout.addLayout(self._build_home_row())
        self._build_safety_rows(layout)
        return group

    def _move_target(self):
        """RobotControlMixin._execute_move 훅 — 콤보로 고른 자세에 '표면 위 여유'를 적용해 돌려준다.

        여유는 Tool +Z 반대 방향으로 뺀다. 그리퍼는 Tool +Z 방향으로 다가가므로
        (calibration.compute_approach_pose 의 가정) 그 반대가 '표면에서 물러나는' 방향이고,
        접근/철수 지점을 구하는 _compute_approach_position 과 같은 계산이다.
        회전(A/B/C)은 바꾸지 않는다.
        """
        pose = self._verify_poses.get(self.move_target_combo.currentData())
        if pose is None:
            return None
        pose = {k: float(v) for k, v in pose.items()}
        hover = self.hover_spin.value()
        if hover > 0:
            pose["x"], pose["y"], pose["z"] = self._compute_approach_position(pose, hover)
        return pose

    def _move_target_label(self):
        hover = self.hover_spin.value()
        where = f"표면 위 {hover}mm" if hover > 0 else "표면까지 (여유 0)"
        return f"체커보드 0번 코너 — {self.move_target_combo.currentText()}, {where}"

    def _set_normal_target_available(self, ok: bool):
        """법선을 못 구했으면 '수직 접근 자세' 항목을 비활성화하고 '회전 유지'로 돌린다."""
        normal_idx = self.move_target_combo.findData("normal")
        self.move_target_combo.model().item(normal_idx).setEnabled(ok)
        if not ok and self.move_target_combo.currentIndex() == normal_idx:
            self.move_target_combo.setCurrentIndex(self.move_target_combo.findData("keep"))

    def _clear_move_targets(self):
        """이전 계산 결과로 이동하지 못하게 비운다 — 새 캡처 시 호출 (체커보드를 옮겼을 수 있음)."""
        self._verify_poses = {}
        self.btn_move.setEnabled(False)
        for labels in (self.target_labels, self.approach_labels):
            for lab in labels.values():
                lab.setText("---")

    def _update_calib_label(self, name: str):
        # 검증 탭은 파일명과 모드 라벨이 분리돼 있다
        self.calib_label.setText(name)
        self.calib_mode_label.setText(f"[{self.calib_mode}]")

    def _update_tcp(self):
        if not self.main.robot:
            return
        tcp = self.main.robot.get_tcp_position()
        if tcp:
            self.current_tcp = tcp
            for axis in ["X", "Y", "Z", "A", "B", "C"]:
                val = tcp.get(axis.lower(), 0)
                self.cur_tcp_labels[axis].setText(f"{val:.2f}")

    def _capture(self):
        if not self.main.camera or not self.main.camera.connected:
            QMessageBox.warning(self, "오류", "카메라가 연결되지 않았습니다")
            return
        if not self.main.camera.is_capture_ready:
            QMessageBox.warning(self, "오류", "카메라가 캡처 준비되지 않았습니다 (Zivid 는 YML 로드 필요)")
            return

        # 새 캡처 = 새 장면. 캡처가 실패해도 이전 타겟으로는 이동하지 못하게 먼저 비운다.
        self._clear_move_targets()
        self.main.statusBar().showMessage("캡처 중...")
        QApplication.processEvents()

        frame = self.main.camera.capture()
        if frame is None:
            self.main.statusBar().showMessage("캡처 실패")
            return

        image = self.main.camera.frame_to_2d_image(frame)
        xyz = self.main.camera.frame_to_point_cloud(frame)
        normals = self.main.camera.frame_to_normals(frame)
        if image is None or xyz is None:
            self.main.statusBar().showMessage("데이터 추출 실패")
            return

        self._update_tcp()

        board_size = (self.board_w.value(), self.board_h.value())
        found, corners, overlay = self.main.camera.detect_checkerboard(image, board_size)

        if not found:
            self.checkerboard_status.setText("체커보드 검출 실패")
            self.checkerboard_status.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self.btn_compute.setEnabled(False)
            self._display_image(image)
            return

        # 0번 코너 픽셀 좌표
        corner0_px = corners[0, 0]
        px, py = int(round(corner0_px[0])), int(round(corner0_px[1]))

        h, w = xyz.shape[:2]
        if not (0 <= px < w and 0 <= py < h):
            self.checkerboard_status.setText("0번 코너가 이미지 영역을 벗어남")
            self.checkerboard_status.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self._display_image(overlay)
            return

        point_3d = xyz[py, px]
        if np.any(np.isnan(point_3d)):
            self.checkerboard_status.setText("0번 코너의 3D 좌표가 유효하지 않습니다 (NaN)")
            self.checkerboard_status.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self._display_image(overlay)
            return

        self.corner_cam = point_3d
        for axis, val in zip(["X", "Y", "Z"], point_3d):
            self.corner_labels[axis].setText(f"{val:.2f}")

        # 0번 코너 주변 XYZ 포인트로 국소 평면 피팅 → 법선 (카메라 좌표계)
        # Zivid normals는 fallback으로 전달
        self.normal_cam = estimate_normal_at_pixel(
            xyz,
            px,
            py,
            patch_radius=15,
            normals=normals,
        )

        if self.normal_cam is not None:
            for axis, val in zip(["X", "Y", "Z"], self.normal_cam):
                self.normal_labels[axis].setText(f"{val:+.4f}")
        else:
            for axis in ["X", "Y", "Z"]:
                self.normal_labels[axis].setText("---")

        # 0번 코너 강조 (빨간 원)
        cv2.circle(overlay, (px, py), 15, (0, 0, 255), 3)
        cv2.putText(overlay, "0", (px + 20, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        self.checkerboard_status.setText(f"체커보드 검출 성공 ({len(corners)} 코너, 0번 코너 표시됨)")
        self.checkerboard_status.setStyleSheet("color: green; font-weight: bold; font-size: 14px;")
        self._display_image(overlay)
        self.btn_compute.setEnabled(True)
        self.main.statusBar().showMessage("캡처 완료 - 타겟 위치 계산 가능")

    def _compute_target(self):
        if self.T_calib is None:
            QMessageBox.warning(self, "오류", "캘리브레이션 파일을 먼저 로드하세요")
            return
        if self.corner_cam is None:
            QMessageBox.warning(self, "오류", "먼저 캡처하여 0번 코너를 검출하세요")
            return
        if self.current_tcp is None:
            QMessageBox.warning(self, "오류", "로봇 TCP 값이 없습니다 (로봇 연결 확인)")
            return

        # 카메라 → base 변환 (모드 분기는 CalibrationContext 가 소유,
        # eye_in_hand 에 필요한 TCP 는 이 탭이 방금 읽어 둔 current_tcp 사용)
        normal_cam = self.normal_cam if self.normal_cam is not None else None
        point_base, normal_base = self.main.calib.cam_to_base(self.corner_cam, normal_cam, tcp=self.current_tcp)
        if point_base is None:
            QMessageBox.critical(self, "오류", f"카메라→base 변환 실패 (모드: {self.calib_mode})")
            return

        # === 타겟 위치 (회전은 현재 TCP 유지) ===
        target = {
            "x": float(point_base[0]),
            "y": float(point_base[1]),
            "z": float(point_base[2]),
            "a": self.current_tcp["a"],
            "b": self.current_tcp["b"],
            "c": self.current_tcp["c"],
        }
        for axis in ["X", "Y", "Z", "A", "B", "C"]:
            self.target_labels[axis].setText(f"{target[axis.lower()]:.2f}")
        poses = {"keep": target}

        # === 수직 접근 자세 (법선 방향) ===
        if normal_base is not None:
            approach = compute_approach_pose(point_base, normal_base, self.current_tcp)
            for axis in ["X", "Y", "Z", "A", "B", "C"]:
                self.approach_labels[axis].setText(f"{approach[axis.lower()]:.2f}")
            poses["normal"] = approach
            logger.info(f"계산된 수직 접근 자세: {approach}")
        else:
            for axis in ["X", "Y", "Z", "A", "B", "C"]:
                self.approach_labels[axis].setText("---")

        # '타겟으로 이동' 후보 등록 → 버튼 활성화 (이동은 RobotControlMixin._execute_move)
        self._verify_poses = poses
        self._set_normal_target_available("normal" in poses)
        self.btn_move.setEnabled(True)

        self.main.statusBar().showMessage(f"타겟 위치: X={target['x']:.2f}, Y={target['y']:.2f}, Z={target['z']:.2f}")
        logger.info(f"계산된 타겟 위치: {target}")


class VisuPickApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisuPick")
        self.setMinimumSize(1200, 800)

        self.robot = None
        self.camera = None
        # 캘리브레이션 상태는 여기 하나만 존재 — 탭들은 VisionTabMixin 프로퍼티로 읽는다
        self.calib = CalibrationContext()
        # 티칭 위치 (탭 공용). 파일로 유지되므로 앱을 껐다 켜도 살아남는다.
        #   home_pose  — Home 복귀 위치
        #   place_pose — 픽 사이클이 물체를 내려놓는 위치
        self.home_pose = None
        self.place_pose = None
        # 관절 좌표 티칭 (A1~A6). Cartesian 포즈와 달리 관절값은 같은 자세를 만드는
        # 해가 하나뿐이라, Home/놓기 복귀를 관절 PTP 로 하면 손목(A6) 감김 방향이
        # 완전히 결정적이 된다 — 진공 호스 꼬임 방지의 핵심 (docs/bin_picking.md 티칭 절).
        self.home_axis = None
        self.place_axis = None
        self._teach_pose_path = settings_paths.settings_path(settings_paths.TEACH_POSES)  # settings/teach_poses.json
        self._load_teach_poses()

        self._init_ui()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # 상단: 공유 연결 섹션
        conn_layout = QHBoxLayout()
        conn_layout.setContentsMargins(0, 0, 0, 0)

        conn_layout.addWidget(QLabel("IP:"))
        self.robot_ip_input = QLineEdit("192.168.20.77")
        self.robot_ip_input.setFixedWidth(120)
        conn_layout.addWidget(self.robot_ip_input)

        conn_layout.addWidget(QLabel("Tool:"))
        self.tool_num_input = QSpinBox()
        self.tool_num_input.setRange(0, 16)
        self.tool_num_input.setValue(1)
        self.tool_num_input.setFixedWidth(50)
        conn_layout.addWidget(self.tool_num_input)

        conn_layout.addWidget(QLabel("Base:"))
        self.base_num_input = QSpinBox()
        self.base_num_input.setRange(0, 16)
        self.base_num_input.setValue(0)
        self.base_num_input.setFixedWidth(50)
        conn_layout.addWidget(self.base_num_input)

        self.btn_connect_robot = QPushButton("로봇 연결")
        self.btn_connect_robot.clicked.connect(self._connect_robot)
        conn_layout.addWidget(self.btn_connect_robot)
        self.robot_status = QLabel("미연결")
        self.robot_status.setStyleSheet("color: red; font-weight: bold;")
        conn_layout.addWidget(self.robot_status)

        conn_layout.addSpacing(15)

        # 카메라 종류 콤보 (Zivid / RealSense 등 — base_camera 인터페이스만 맞으면 추가 가능)
        conn_layout.addWidget(QLabel("카메라:"))
        self.camera_type_combo = QComboBox()
        self.camera_type_combo.addItems(list_available_camera_names())
        self.camera_type_combo.setToolTip(
            "카메라 종류 선택. SDK가 설치된 카메라만 연결 가능.\n"
            "Zivid: 정밀(0.1mm). RealSense: 저렴/빠름(~2mm).\n"
            "Percipio: 산업용 GigE(~1.5mm @1m, IP65, FM815-IX-E1 등)."
        )
        conn_layout.addWidget(self.camera_type_combo)

        self.btn_connect_camera = QPushButton("카메라 연결")
        self.btn_connect_camera.clicked.connect(self._connect_camera)
        conn_layout.addWidget(self.btn_connect_camera)
        self.camera_status = QLabel("미연결")
        self.camera_status.setStyleSheet("color: red; font-weight: bold;")
        conn_layout.addWidget(self.camera_status)

        conn_layout.addSpacing(15)

        self.btn_load_settings = QPushButton("카메라 설정 파일")
        self.btn_load_settings.clicked.connect(self._load_camera_settings)
        conn_layout.addWidget(self.btn_load_settings)
        self.settings_label = QLabel("미로드")
        conn_layout.addWidget(self.settings_label)

        conn_layout.addSpacing(15)

        self.btn_save_capture = QPushButton("💾 원본 저장")
        self.btn_save_capture.setToolTip(
            "현재 활성 탭에 캡처된 원본 이미지를 무손실 PNG 로 저장한다 (개발/튜닝용).\n"
            "탭 종류와 무관하게 동작하며, 저장 시 파일 이름을 지정할 수 있다.\n"
            "저장 위치: data/debug_captures/"
        )
        self.btn_save_capture.setStyleSheet("background-color: #607D8B; color: white;")
        self.btn_save_capture.clicked.connect(self._save_current_capture)
        conn_layout.addWidget(self.btn_save_capture)

        self.btn_save_render = QPushButton("🖼 렌더링 저장")
        self.btn_save_render.setToolTip(
            "현재 활성 탭에서 **보이는 뷰를 그대로** 무손실 PNG 로 저장한다.\n"
            "· 2D 뷰: 검출 bbox·마스크·OBB·여는 방향 화살표·ROI 등 오버레이 포함\n"
            "· 3D 뷰: 포인트클라우드·Bin Box·Tool 좌표축 등 현재 시점 스크린샷\n"
            "저장 위치: data/debug_captures/"
        )
        self.btn_save_render.setStyleSheet("background-color: #455A64; color: white;")
        self.btn_save_render.clicked.connect(self._save_rendered_capture)
        conn_layout.addWidget(self.btn_save_render)

        conn_layout.addStretch()

        conn_widget = QWidget()
        conn_widget.setLayout(conn_layout)
        conn_widget.setFixedHeight(conn_widget.sizeHint().height())
        main_layout.addWidget(conn_widget)

        # 탭
        self.tabs = QTabWidget()
        self.data_tab = DataCollectionTab(self)
        self.verification_tab = VerificationTab(self)
        self.bin_picking_tab = BinPickingTab(self)
        self.cad_matching_tab = CADMatchingTab(self)
        self.surface_tracking_tab = SurfaceTrackingTab(self)
        self.tabs.addTab(self.data_tab, "데이터 수집")
        self.tabs.addTab(self.verification_tab, "검증")
        self.tabs.addTab(self.bin_picking_tab, "Bin Picking")
        self.tabs.addTab(self.cad_matching_tab, "CAD 매칭")
        self.tabs.addTab(self.surface_tracking_tab, "표면 추적")
        main_layout.addWidget(self.tabs)

        # === 비상정지(Space) — 창 전체에서 단일 등록 후 현재 탭으로 디스패치 ===
        # 탭마다 따로 등록하면 (a) 탭 밖(연결 영역)에 포커스가 있을 때 안 먹고
        # (b) 여러 등록이 겹쳐 ambiguous 가 될 수 있다.
        sc_estop = QShortcut(QKeySequence(Qt.Key_Space), self)
        sc_estop.setContext(Qt.WindowShortcut)
        sc_estop.activated.connect(self._emergency_stop_current_tab)

        # 모든 버튼에서 키보드 포커스를 제거한다.
        # Space 는 Qt 에서 '포커스된 버튼 누르기' 기본 키라, 버튼에 포커스가 있으면
        # 비상정지 단축키 대신 그 버튼이 눌린다 (실제로 '로봇 연결' 버튼이 눌려
        # 연결이 끊기는 사고가 있었다). 버튼은 마우스로만 쓰므로 NoFocus 가 안전하다.
        for btn in self.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.NoFocus)

        self.statusBar().showMessage("프로그램 시작됨")

    def _emergency_stop_current_tab(self):
        """Space → 현재 활성 탭의 비상정지. 로봇 제어가 없는 탭이면 무시."""
        tab = self.tabs.currentWidget()
        estop = getattr(tab, "_emergency_stop", None)
        if callable(estop):
            estop()
        else:
            self.statusBar().showMessage("이 탭에는 로봇 제어가 없습니다 (비상정지 무시)")

    def _current_visible_view(self):
        """현재 활성 탭에서 **화면에 보이는** 뷰 위젯.

        2D/3D 를 QStackedWidget 으로 전환하는 탭은 그 중 보이는 것을 돌려준다
        (CAD 매칭의 CAD 뷰·클러스터 뷰도 자동 포함). 스택이 없는 탭은 2D 라벨.
        """
        tab = self.tabs.currentWidget()
        stack = getattr(tab, "view_stack", None)
        if stack is not None:
            return stack.currentWidget()
        for attr in ("view_2d", "image_label"):
            view = getattr(tab, attr, None)
            if view is not None:
                return view
        return None

    def ask_debug_filename(self, kind: str, prefix: str, ext: str, detail: str = ""):
        """data/debug_captures/ 에 저장할 파일 경로를 사용자에게 묻는다. 취소하면 None.

        '원본 저장'·'렌더링 저장'·'실시간 영상 저장'이 **같은 절차**를 쓰도록 한 곳에 모았다:
        이름 입력 → 경로 구분자 차단(하위 폴더 생성 방지) → 확장자 보정 → 덮어쓰기 확인.
        """
        out_dir = Path(__file__).resolve().parent / "data" / "debug_captures"
        out_dir.mkdir(parents=True, exist_ok=True)

        tab_name = self.tabs.tabText(self.tabs.currentIndex())
        parts = [f"탭: {tab_name}"] + ([detail] if detail else []) + [f"{ext.upper()} 저장"]
        name, ok = QInputDialog.getText(
            self,
            f"{kind} 저장",
            f"파일 이름 ({', '.join(parts)}):",
            text=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        if not ok:
            return None
        name = Path(name.strip()).name  # 경로 구분자 제거 (하위 폴더 생성 방지)
        if not name:
            QMessageBox.warning(self, "오류", "파일 이름이 비어 있습니다")
            return None
        if not name.lower().endswith(f".{ext.lower()}"):
            name += f".{ext.lower()}"

        path = out_dir / name
        if path.exists():
            ret = QMessageBox.question(
                self,
                "덮어쓰기 확인",
                f"이미 존재하는 파일입니다:\n{path}\n\n덮어쓸까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ret != QMessageBox.Yes:
                return None
        return path

    def _save_image_to_debug(self, img, kind: str, prefix: str):
        """[개발용] 이미지를 data/debug_captures/ 에 PNG 로 저장 (파일 이름 사용자 지정)."""
        h, w = img.shape[:2]
        path = self.ask_debug_filename(kind, prefix, "png", f"해상도 {w}×{h}")
        if path is None:
            return

        if not cv2.imwrite(str(path), img):
            QMessageBox.critical(self, "오류", f"저장 실패:\n{path}")
            return
        self.statusBar().showMessage(f"💾 {kind} 저장: {path} ({w}×{h})")
        QMessageBox.information(self, "저장 완료", f"{kind} · {w}×{h}\n\n{path}")

    def _save_current_capture(self):
        """[개발용] **현재 활성 탭**의 캡처 원본 이미지를 저장 (오버레이 없음).

        모든 탭이 `self.current_image`(BGR) 를 공통으로 쓰므로 탭 종류를 가리지 않는다.
        """
        tab = self.tabs.currentWidget()
        tab_name = self.tabs.tabText(self.tabs.currentIndex())
        img = getattr(tab, "current_image", None)
        if img is None:
            QMessageBox.warning(
                self,
                "오류",
                f"'{tab_name}' 탭에 캡처된 이미지가 없습니다.\n해당 탭에서 먼저 캡처하세요.",
            )
            return
        self._save_image_to_debug(img, "원본 이미지", "capture")

    def _save_rendered_capture(self):
        """[개발용] **현재 화면에 보이는 뷰를 그대로** 이미지로 저장.

        - **2D 뷰**: 검출 bbox·마스크·OBB·여는 방향 화살표·ROI 등 오버레이를 포함한
          `_make_overlay_image()` 결과 (= 화면에 그려지는 바로 그 이미지).
        - **3D 뷰**: PyVista 플로터의 `screenshot()` (포인트클라우드·Bin Box·Tool 좌표축 등
          현재 카메라 시점 그대로). CAD 매칭의 CAD 뷰·클러스터 뷰도 동일하게 동작.

        결과 보고·문서용 스크린샷을 만들 때 유용하다.
        """
        tab_name = self.tabs.tabText(self.tabs.currentIndex())
        view = self._current_visible_view()
        if view is None:
            QMessageBox.warning(self, "오류", f"'{tab_name}' 탭에는 저장할 뷰가 없습니다.")
            return

        if hasattr(view, "_make_overlay_image"):  # 2D 이미지 라벨
            img = view._make_overlay_image()
            if img is None:
                QMessageBox.warning(
                    self,
                    "오류",
                    f"'{tab_name}' 탭에 표시된 이미지가 없습니다.\n해당 탭에서 먼저 캡처하세요.",
                )
                return
            self._save_image_to_debug(img, "렌더링 이미지(2D)", "render")
            return

        plotter = getattr(view, "plotter", None)  # 3D 포인트클라우드 뷰
        if plotter is None:
            QMessageBox.warning(self, "오류", f"'{tab_name}' 탭의 현재 뷰는 저장할 수 없습니다.")
            return
        try:
            shot = plotter.screenshot(return_img=True)  # RGB (H, W, 3 또는 4)
        except Exception as e:
            QMessageBox.critical(self, "오류", f"3D 뷰 캡처 실패:\n{e}")
            return
        if shot is None:
            QMessageBox.warning(self, "오류", "3D 뷰를 캡처하지 못했습니다.")
            return
        shot = np.asarray(shot)
        if shot.ndim == 3 and shot.shape[2] == 4:  # RGBA → RGB
            shot = shot[:, :, :3]
        img = cv2.cvtColor(shot, cv2.COLOR_RGB2BGR)  # cv2.imwrite 는 BGR
        self._save_image_to_debug(img, "3D 뷰 이미지", "view3d")

    # ------------------------------------------------------------
    # 티칭 위치 (Home / 놓기) 영구 저장
    # ------------------------------------------------------------
    # 예전에는 로봇에 연결할 때마다 그 순간의 TCP 를 Home 으로 잡고, 놓기 위치는
    # 매번 새로 티칭해야 했다. 셀 배치가 고정된 현장에서는 두 위치가 거의 바뀌지
    # 않는데 재시작마다 다시 잡아야 하는 게 번거롭고, "연결 순간의 자세"가 그대로
    # Home 이 되므로 로봇이 어디 있느냐에 따라 Home 이 매번 달라지는 문제도 있었다.
    # 그래서 Grasp 설정(grasp_config.json) · Bin Box(bin_box.json) 와 같은 방식으로
    # settings/teach_poses.json 에 저장해 둔다 (settings_paths.py).
    #
    # 주의: 저장된 값은 **저장 당시의 Tool / Base 번호 기준**이다. Tool/Base 를 바꿔서
    # 재연결하면 좌표 의미가 달라지므로 Home / 놓기 위치를 다시 티칭해야 한다.

    # 모션에 실제로 쓰는 6개 키 (KUKA FRAME). get_tcp_position 은 $POS_ACT 를 파싱하므로
    # 여기에 더해 s/t(Status·Turn)·e1~e6(외부축)도 함께 들어온다 — 지금은 쓰지 않지만
    # 저장·복원 때 버리지 않는다. 새로 티칭한 포즈와 파일에서 복원한 포즈의 내용이
    # 달라지면 나중에 이 값들을 쓰게 됐을 때 재현이 안 되는 버그가 되기 때문.
    POSE_KEYS = ("x", "y", "z", "a", "b", "c")

    def _valid_pose(self, pose) -> bool:
        """저장 파일이 손상됐을 때 이상한 좌표로 로봇을 보내지 않도록 형식을 검사한다.
        6개 필수 키가 모두 숫자여야 통과하고, 그 밖의 키(s/t/e1~e6)는 있어도 그만이다."""
        return isinstance(pose, dict) and all(isinstance(pose.get(k), (int, float)) for k in self.POSE_KEYS)

    AXIS_KEYS = ("a1", "a2", "a3", "a4", "a5", "a6")

    def _valid_axis(self, axis) -> bool:
        """관절 티칭값 형식 검사 — a1~a6 이 모두 숫자여야 관절 PTP 에 쓸 수 있다."""
        return isinstance(axis, dict) and all(isinstance(axis.get(k), (int, float)) for k in self.AXIS_KEYS)

    def _load_teach_poses(self):
        """앱 시작 시 저장된 Home / 놓기 위치 복원. 파일이 없으면 조용히 넘어간다
        (로봇 연결 시점에 현재 TCP 로 초기화된다)."""
        try:
            if not os.path.exists(self._teach_pose_path):
                return
            with open(self._teach_pose_path) as f:
                data = json.load(f)
            for key in ("home_pose", "place_pose"):
                pose = data.get(key)
                if pose is None:
                    continue
                if self._valid_pose(pose):
                    # 필수 6개 키 외의 값(s/t/e1~e6)도 그대로 살려 둔다
                    setattr(self, key, {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in pose.items()})
                else:
                    logger.warning(f"티칭 위치 '{key}' 형식이 올바르지 않아 무시함: {pose}")
            for key in ("home_axis", "place_axis"):
                axis = data.get(key)
                if axis is None:
                    continue
                if self._valid_axis(axis):
                    setattr(self, key, {k: float(axis[k]) for k in self.AXIS_KEYS})
                else:
                    logger.warning(f"관절 티칭 '{key}' 형식이 올바르지 않아 무시함: {axis}")
            logger.info(
                f"티칭 위치 로드: {self._teach_pose_path} "
                f"(home={self.home_pose is not None}, place={self.place_pose is not None}, "
                f"home_axis={self.home_axis is not None}, place_axis={self.place_axis is not None})"
            )
        except Exception as e:
            logger.warning(f"티칭 위치 로드 실패: {e}")

    def _save_teach_poses(self):
        """Home / 놓기 위치를 파일에 기록. 재설정 버튼과 로봇 최초 연결에서 호출한다."""
        try:
            with open(self._teach_pose_path, "w") as f:
                json.dump(
                    {
                        "home_pose": self.home_pose,
                        "place_pose": self.place_pose,
                        "home_axis": self.home_axis,
                        "place_axis": self.place_axis,
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            logger.warning(f"티칭 위치 저장 실패: {e}")

    def _broadcast_calibration_loaded(self, name: str):
        """캘리브레이션이 어느 탭에서 로드되든 모든 탭의 라벨/후처리를 갱신한다.
        (상태는 self.calib 하나뿐이므로 데이터는 이미 공유 — 여기서는 UI 만 맞춘다.)"""
        for tab in (getattr(self, t, None) for t in ("bin_picking_tab", "cad_matching_tab", "surface_tracking_tab", "verification_tab")):
            if tab is None:
                continue
            try:
                tab._update_calib_label(name)
                tab._on_calibration_loaded()
            except Exception as e:
                logger.warning(f"캘리브레이션 방송 중 탭 갱신 실패: {e}")

    def _connect_robot(self):
        """로봇 연결 / 해제 토글 (카메라와 동일한 패턴).
        해제해도 KRL(ext_move) 쪽에서 이미 실행 중인 모션은 계속 진행된다 —
        정지가 필요하면 해제 전에 비상정지/큐 비우기를 사용할 것."""
        # 이미 연결되어 있으면 해제만 수행
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception as e:
                logger.warning(f"로봇 disconnect 중 오류 (무시): {e}")
            self.robot = None
            # home_pose / place_pose 는 지우지 않는다 — teach_poses.json 으로 유지되는
            # 티칭 값이라 연결 해제·재연결·앱 재시작에도 살아남아야 한다.
            self.robot_status.setText("미연결")
            self.robot_status.setStyleSheet("color: red; font-weight: bold;")
            self.btn_connect_robot.setText("로봇 연결")
            self.robot_ip_input.setEnabled(True)
            self.tool_num_input.setEnabled(True)
            self.base_num_input.setEnabled(True)
            self.statusBar().showMessage("로봇 연결 해제됨 (IP/Tool/Base 변경 후 재연결 가능)")
            return

        # 연결 시도
        try:
            ip = self.robot_ip_input.text().strip()
            tool = self.tool_num_input.value()
            base = self.base_num_input.value()
            self.robot = KUKARobot(ip, tool_num=tool, base_num=base)
            if self.robot.connect():
                self.robot_status.setText("연결됨")
                self.robot_status.setStyleSheet("color: green; font-weight: bold;")
                self.btn_connect_robot.setText("로봇 연결 해제")
                self.robot_ip_input.setEnabled(False)
                self.tool_num_input.setEnabled(False)
                self.base_num_input.setEnabled(False)

                # 티칭 위치 초기화 — 저장된 값이 있으면 그대로 쓰고,
                # 없을 때만(=최초 실행) 연결 시점의 TCP 로 잡아 파일에 남긴다.
                taught = []
                if self.home_pose is None or self.place_pose is None:
                    cur = self.robot.get_tcp_position()
                    cur_axis = self.robot.get_axis_position()  # 관절값도 같이 티칭 (A6 감김 리셋용)
                    if cur:
                        if self.home_pose is None:
                            self.home_pose = cur
                            self.home_axis = dict(cur_axis) if cur_axis else None
                            taught.append("Home")
                        if self.place_pose is None:
                            self.place_pose = dict(cur)  # 같은 dict 를 공유하면 한쪽 수정이 다른 쪽에 번진다
                            self.place_axis = dict(cur_axis) if cur_axis else None
                            taught.append("놓기")
                        self._save_teach_poses()
                    else:
                        logger.warning("현재 TCP 를 읽지 못해 티칭 위치를 초기화하지 못했습니다")
                # 구버전 teach_poses.json (관절값 없음) 감지 — 자동으로 채우면 안 된다:
                # 지금 로봇이 그 티칭 지점에 서 있다는 보장이 없어서, 현재 관절값을
                # 넣으면 엉뚱한 자세가 "Home"이 된다. 재티칭을 안내만 한다.
                missing_axis = [n for n, a in (("Home", self.home_axis), ("놓기", self.place_axis)) if a is None]
                if not taught and missing_axis:
                    logger.warning(
                        f"{'/'.join(missing_axis)} 위치에 관절 티칭값이 없음 — 해당 재설정 버튼으로 다시 티칭하면 관절 복귀(호스 꼬임 방지)가 활성화됩니다"
                    )
                    self.statusBar().showMessage(
                        f"⚠ {'/'.join(missing_axis)} 위치를 재티칭하세요 — 관절값이 없어 Cartesian 복귀로 동작 중 (호스 꼬임 방지 비활성)"
                    )
                if taught:
                    logger.info(f"{'/'.join(taught)} 위치를 현재 TCP 로 초기화: {self.home_pose}")
                    pose_msg = f"{'/'.join(taught)} 위치를 현재 TCP 로 설정"
                else:
                    logger.info(f"저장된 티칭 위치 사용 (home={self.home_pose}, place={self.place_pose})")
                    pose_msg = "저장된 Home/놓기 위치 복원"

                self.statusBar().showMessage(f"로봇 연결 성공 (Tool:{tool}, Base:{base}) — {pose_msg}")
                self.data_tab._update_tcp()
                self.verification_tab._update_tcp()
                self.verification_tab._on_robot_connected()  # Home 버튼·모드 라벨 (RobotControlMixin)
                # bin picking / CAD 매칭 탭에도 home 저장 알림 (UI 갱신)
                if hasattr(self, "bin_picking_tab"):
                    self.bin_picking_tab._on_robot_connected()
                if hasattr(self, "cad_matching_tab"):
                    self.cad_matching_tab._on_robot_connected()
                if hasattr(self, "surface_tracking_tab"):
                    self.surface_tracking_tab._on_robot_connected()
            else:
                self.robot_status.setText("연결 실패")
                self.robot = None
        except Exception as e:
            QMessageBox.critical(self, "오류", f"로봇 연결 실패:\n{e}")
            # 반쯤 생성된 인스턴스가 남으면 토글이 "연결됨"으로 착각 → 반드시 정리
            self.robot = None

    def _connect_camera(self):
        """카메라 연결 / 해제 토글.
        연결 후 사용자가 다른 카메라로 바꾸려면 일단 해제 → 콤보 변경 → 재연결."""
        # 이미 연결되어 있으면 해제만 수행
        if self.camera is not None and self.camera.connected:
            try:
                self.camera.disconnect()
            except Exception as e:
                logger.warning(f"카메라 disconnect 중 오류 (무시): {e}")
            self.camera = None
            self.camera_status.setText("미연결")
            self.camera_status.setStyleSheet("color: red; font-weight: bold;")
            self.btn_connect_camera.setText("카메라 연결")
            self.camera_type_combo.setEnabled(True)
            self.settings_label.setText("미로드")
            self.statusBar().showMessage("카메라 연결 해제됨 (다른 카메라 선택 후 재연결 가능)")
            return

        # 연결 시도
        kind = self.camera_type_combo.currentText()
        try:
            self.camera = create_camera(kind)  # factory: 지연 import + 인스턴스화
            if self.camera.connect():
                self.camera_status.setText(f"연결됨 ({kind})")
                self.camera_status.setStyleSheet("color: green; font-weight: bold;")
                self.btn_connect_camera.setText("카메라 연결 해제")
                self.camera_type_combo.setEnabled(False)
                self.statusBar().showMessage(f"{kind} 카메라 연결 성공")
            else:
                self.camera_status.setText(f"{kind} 연결 실패")
                self.camera = None
        except Exception as e:
            QMessageBox.critical(self, "오류", f"카메라 연결 실패:\n{e}")
            self.camera = None

    def _load_camera_settings(self):
        # 카메라 종류별 파일 필터 (Zivid → YML, RealSense → JSON 등).
        # 카메라 연결 전이면 콤보 현재값 기준, 연결 후면 그 카메라의 종류 기준.
        kind = self.camera_type_combo.currentText()
        camera_filter = get_settings_file_filter(kind)
        file_filter = f"{camera_filter};;All Files (*)"

        # DontUseNativeDialog: VTK/PyVista가 OpenGL context를 점유하고 있어 GNOME/KDE
        # native 다이얼로그가 빈 창으로 뜨는 문제 회피 (Linux + PySide6 + PyVista 조합).
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"카메라 설정 파일 선택 ({kind})",
            str(Path(__file__).parent / "config"),
            file_filter,
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if path and self.camera:
            if self.camera.load_settings(path):
                self.settings_label.setText(Path(path).name)
                self.statusBar().showMessage(f"카메라 설정 로드: {Path(path).name}")
            else:
                QMessageBox.warning(self, "오류", "카메라 설정 로드 실패")
        elif not self.camera:
            QMessageBox.warning(self, "오류", "카메라를 먼저 연결하세요")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 두 탭의 이미지 모두 리프레시
        if hasattr(self, "data_tab"):
            self.data_tab._refresh_image()
        if hasattr(self, "verification_tab"):
            self.verification_tab._refresh_image()

    def closeEvent(self, event):
        # PyVista QtInteractor와 살아있는 QTimer가 Qt 위젯 destroy 순서와 꼬여
        # segfault를 내는 케이스가 잦다. 명시적으로 먼저 정리.
        for tab_attr in ("bin_picking_tab", "cad_matching_tab", "surface_tracking_tab"):
            tab = getattr(self, tab_attr, None)
            if tab is None:
                continue
            timer = getattr(tab, "_mode_timer", None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:
                    pass
            for view_attr in ("view_3d", "view_cad", "view_cluster"):
                view = getattr(tab, view_attr, None)
                if view is not None:
                    try:
                        view.plotter.close()
                    except Exception:
                        pass

        if self.robot:
            self.robot.disconnect()
        if self.camera:
            self.camera.disconnect()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = VisuPickApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
