from __future__ import annotations

import os
import sys
import threading
import time

import qdarkstyle
from openai import OpenAI
from PIL import Image
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from config import DISCLAIMER, OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
from tools.report_generator import build_report
from tools.tumor_detector import TumorDetector, visualize_result


class SignalBus(QObject):
    ai_reply = pyqtSignal(str)
    ai_error = pyqtSignal(str)


bus = SignalBus()


class ImageViewer(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._zoom = 1.0
        self.setDragMode(self.ScrollHandDrag)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._scene.clear()
        item = QGraphicsPixmapItem(pixmap)
        self._scene.addItem(item)
        self.resetTransform()
        self._zoom = 1.0
        rect = self._scene.itemsBoundingRect()
        self.setSceneRect(rect)
        self.fitInView(rect, Qt.KeepAspectRatio)

    def set_image(self, path: str) -> None:
        self.set_pixmap(QPixmap(path))

    def set_pil(self, image: Image.Image) -> None:
        data = image.convert("RGBA").tobytes("raw", "RGBA")
        qimg = QImage(data, image.width, image.height, QImage.Format_RGBA8888).copy()
        self.set_pixmap(QPixmap.fromImage(qimg))

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._zoom *= factor
        self.scale(factor, factor)


class TumorDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("脑肿瘤影像辅助分析系统")
        self.resize(1220, 760)
        self.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())

        self.detector = TumorDetector()
        self.client = (
            OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
            if OPENAI_API_KEY
            else None
        )
        self.chat_history = [
            {
                "role": "system",
                "content": (
                    "你是医学影像辅助分析助手。请基于模型输出解释结果，"
                    "明确提示系统不能替代专业医生诊断。"
                ),
            }
        ]

        self.image_path: str | None = None
        self.current_result = None
        self.visualized_image: Image.Image | None = None
        self.crop_image: Image.Image | None = None
        self.showing_crop = False

        bus.ai_reply.connect(self.on_ai_reply)
        bus.ai_error.connect(self.on_ai_error)
        self._build_ui()

    def _build_ui(self) -> None:
        tabs = QTabWidget(self)
        tabs.addTab(self._make_detect_tab(), "检测分析")
        tabs.addTab(self._make_history_tab(), "历史记录")

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)

    def _make_detect_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        top = QHBoxLayout()
        upload_btn = QPushButton("上传图像")
        upload_btn.clicked.connect(self.upload_image)
        self.detect_btn = QPushButton("开始检测")
        self.detect_btn.setEnabled(False)
        self.detect_btn.clicked.connect(self.detect)
        self.time_label = QLabel("用时: - 秒")
        history_btn = QPushButton("查看历史")
        history_btn.clicked.connect(lambda: self.findChild(QTabWidget).setCurrentIndex(1))
        top.addWidget(upload_btn)
        top.addWidget(self.detect_btn)
        top.addSpacing(20)
        top.addWidget(self.time_label)
        top.addStretch()
        top.addWidget(history_btn)
        layout.addLayout(top)

        image_splitter = QSplitter(Qt.Horizontal)
        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout(original_group)
        self.original_view = ImageViewer()
        original_layout.addWidget(self.original_view)
        image_splitter.addWidget(original_group)

        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout(result_group)
        self.result_view = ImageViewer()
        result_layout.addWidget(self.result_view)
        result_actions = QHBoxLayout()
        self.crop_btn = QPushButton("裁剪疑似区域")
        self.crop_btn.setEnabled(False)
        self.crop_btn.clicked.connect(self.extract_crop)
        self.reset_btn = QPushButton("查看完整结果")
        self.reset_btn.setEnabled(False)
        self.reset_btn.clicked.connect(self.reset_result_image)
        result_actions.addWidget(self.crop_btn)
        result_actions.addWidget(self.reset_btn)
        result_layout.addLayout(result_actions)
        image_splitter.addWidget(result_group)
        image_splitter.setStretchFactor(0, 1)
        image_splitter.setStretchFactor(1, 1)
        layout.addWidget(image_splitter, 4)

        bottom = QSplitter(Qt.Horizontal)
        info_group = QGroupBox("结构化检测信息")
        form = QFormLayout(info_group)
        self.count_label = QLabel("0")
        self.type_label = QLabel("-")
        self.conf_label = QLabel("-")
        self.box_label = QLabel("-")
        self.area_label = QLabel("-")
        for label in (
            self.count_label,
            self.type_label,
            self.conf_label,
            self.box_label,
            self.area_label,
        ):
            label.setStyleSheet("color: #80DEEA;")
        form.addRow("目标数量:", self.count_label)
        form.addRow("疑似类别:", self.type_label)
        form.addRow("置信度:", self.conf_label)
        form.addRow("坐标:", self.box_label)
        form.addRow("分割面积:", self.area_label)
        disclaimer = QLabel(DISCLAIMER)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #FFCC80;")
        form.addRow("医疗提示:", disclaimer)
        bottom.addWidget(info_group)

        ai_group = QGroupBox("AI 辅助解释")
        ai_layout = QVBoxLayout(ai_group)
        self.chat_text = QTextEdit()
        self.chat_text.setReadOnly(True)
        ai_layout.addWidget(self.chat_text)
        chat_actions = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("输入问题，例如：请解释检测结果")
        send_btn = QPushButton("发送")
        send_btn.clicked.connect(self.user_send_message)
        report_btn = QPushButton("生成报告")
        report_btn.clicked.connect(self.generate_report)
        chat_actions.addWidget(self.chat_input)
        chat_actions.addWidget(send_btn)
        chat_actions.addWidget(report_btn)
        ai_layout.addLayout(chat_actions)
        bottom.addWidget(ai_group)
        bottom.setStretchFactor(0, 1)
        bottom.setStretchFactor(1, 2)
        layout.addWidget(bottom, 2)

        return page

    def _make_history_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.history_table = QTableWidget(0, 5)
        self.history_table.setHorizontalHeaderLabels(["文件", "用时(s)", "类别", "置信度", "坐标"])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.history_table)
        return page

    def upload_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像",
            "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp)",
        )
        if not path:
            return
        self.image_path = path
        self.original_view.set_image(path)
        self.result_view._scene.clear()
        self.detect_btn.setEnabled(True)
        self.chat_text.clear()
        self._reset_info()

    def _reset_info(self) -> None:
        self.count_label.setText("0")
        self.type_label.setText("-")
        self.conf_label.setText("-")
        self.box_label.setText("-")
        self.area_label.setText("-")
        self.time_label.setText("用时: - 秒")
        self.crop_btn.setEnabled(False)
        self.reset_btn.setEnabled(False)
        self.current_result = None
        self.visualized_image = None
        self.crop_image = None
        self.showing_crop = False

    def detect(self) -> None:
        if not self.image_path:
            return
        self._reset_info()
        start = time.time()
        detection = self.detector.predict(self.image_path, save=False)
        elapsed = time.time() - start
        self.current_result = detection
        self.visualized_image = visualize_result(self.image_path, detection.raw_result)
        self.result_view.set_pil(self.visualized_image)
        self.time_label.setText(f"用时: {elapsed:.3f} 秒")

        self.count_label.setText(str(detection.count))
        if detection.detections:
            first = detection.detections[0]
            self.type_label.setText(first.label)
            self.conf_label.setText(f"{first.confidence:.2%}")
            x1, y1, x2, y2 = first.box_xyxy
            self.box_label.setText(f"({x1}, {y1})-({x2}, {y2})")
            self.area_label.setText(str(first.mask_area or "-"))
            self.crop_btn.setEnabled(True)
            self.reset_btn.setEnabled(True)
        else:
            self.type_label.setText("未检测到明显肿瘤目标")

        row = self.history_table.rowCount()
        self.history_table.insertRow(row)
        self.history_table.setItem(row, 0, QTableWidgetItem(os.path.basename(self.image_path)))
        self.history_table.setItem(row, 1, QTableWidgetItem(f"{elapsed:.2f}"))
        self.history_table.setItem(row, 2, QTableWidgetItem(self.type_label.text()))
        self.history_table.setItem(row, 3, QTableWidgetItem(self.conf_label.text()))
        self.history_table.setItem(row, 4, QTableWidgetItem(self.box_label.text()))

        self.generate_report()

    def extract_crop(self) -> None:
        if not self.current_result or not self.current_result.detections or not self.image_path:
            return
        x1, y1, x2, y2 = self.current_result.detections[0].box_xyxy
        self.crop_image = Image.open(self.image_path).convert("RGB").crop((x1, y1, x2, y2))
        self.result_view.set_pil(self.crop_image)
        self.showing_crop = True

    def reset_result_image(self) -> None:
        if self.visualized_image is not None:
            self.result_view.set_pil(self.visualized_image)
            self.showing_crop = False

    def generate_report(self) -> None:
        if not self.current_result:
            return
        report = build_report(self.current_result)
        self.chat_text.append(f"系统报告:\n{report}\n")
        if self.client:
            self.chat_history.append({"role": "user", "content": report})
            threading.Thread(target=self._ai_request, daemon=True).start()
        else:
            self.chat_text.append("AI 辅助解释未启用：请在 .env 中配置 OPENAI_API_KEY。\n")

    def user_send_message(self) -> None:
        message = self.chat_input.text().strip()
        if not message:
            return
        self.chat_text.append(f"用户: {message}")
        self.chat_input.clear()
        self.chat_history.append({"role": "user", "content": message})
        if not self.client:
            self.chat_text.append("AI 辅助解释未启用：请在 .env 中配置 OPENAI_API_KEY。\n")
            return
        threading.Thread(target=self._ai_request, daemon=True).start()

    def _ai_request(self) -> None:
        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=self.chat_history,
                stream=False,
            )
            answer = response.choices[0].message.content
            bus.ai_reply.emit(answer)
        except Exception as exc:
            bus.ai_error.emit(str(exc))

    def on_ai_reply(self, text: str) -> None:
        self.chat_text.append(f"AI 辅助解释: {text}\n")
        self.chat_history.append({"role": "assistant", "content": text})

    def on_ai_error(self, error: str) -> None:
        self.chat_text.append(f"AI 请求失败: {error}\n")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TumorDetectionApp()
    window.show()
    sys.exit(app.exec_())
