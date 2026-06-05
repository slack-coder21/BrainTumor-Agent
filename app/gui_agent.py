from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import qdarkstyle
from PIL import Image
from PyQt5.QtCore import Qt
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
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from agent.brain_tumor_agent import BrainTumorAgent
from config import DISCLAIMER


class ImageViewer(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(self.ScrollHandDrag)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._scene.clear()
        item = QGraphicsPixmapItem(pixmap)
        self._scene.addItem(item)
        self.resetTransform()
        rect = self._scene.itemsBoundingRect()
        self.setSceneRect(rect)
        self.fitInView(rect, Qt.KeepAspectRatio)

    def set_image_path(self, path: str | Path) -> None:
        self.set_pixmap(QPixmap(str(path)))

    def set_pil(self, image: Image.Image) -> None:
        rgba = image.convert("RGBA")
        data = rgba.tobytes("raw", "RGBA")
        qimg = QImage(data, rgba.width, rgba.height, QImage.Format_RGBA8888).copy()
        self.set_pixmap(QPixmap.fromImage(qimg))

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)


class AgentWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BrainTumor-Agent")
        self.resize(1360, 820)
        self.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
        self.agent = BrainTumorAgent()
        self.image_path: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        upload_btn = QPushButton("上传图像")
        upload_btn.clicked.connect(self.upload_image)
        analyze_btn = QPushButton("Agent 分析")
        analyze_btn.clicked.connect(self.analyze_image)
        save_btn = QPushButton("保存病例")
        save_btn.clicked.connect(self.save_case)
        history_btn = QPushButton("查询历史")
        history_btn.clicked.connect(self.query_history)
        eval_btn = QPushButton("模型评估")
        eval_btn.clicked.connect(self.evaluate_model)
        top.addWidget(upload_btn)
        top.addWidget(analyze_btn)
        top.addWidget(save_btn)
        top.addWidget(history_btn)
        top.addWidget(eval_btn)
        top.addStretch()
        layout.addLayout(top)

        main = QSplitter(Qt.Horizontal)

        image_group = QGroupBox("影像与检测结果")
        image_layout = QVBoxLayout(image_group)
        self.original_view = ImageViewer()
        self.result_view = ImageViewer()
        image_layout.addWidget(QLabel("原图"))
        image_layout.addWidget(self.original_view, 1)
        image_layout.addWidget(QLabel("Agent 检测结果"))
        image_layout.addWidget(self.result_view, 1)
        main.addWidget(image_group)

        info_group = QGroupBox("结构化结果")
        info_layout = QVBoxLayout(info_group)
        form = QFormLayout()
        self.count_label = QLabel("-")
        self.type_label = QLabel("-")
        self.conf_label = QLabel("-")
        self.box_label = QLabel("-")
        self.area_label = QLabel("-")
        self.ratio_label = QLabel("-")
        for label in (
            self.count_label,
            self.type_label,
            self.conf_label,
            self.box_label,
            self.area_label,
            self.ratio_label,
        ):
            label.setStyleSheet("color: #80DEEA;")
        form.addRow("目标数量:", self.count_label)
        form.addRow("疑似类别:", self.type_label)
        form.addRow("置信度:", self.conf_label)
        form.addRow("坐标:", self.box_label)
        form.addRow("分割面积:", self.area_label)
        form.addRow("图像占比:", self.ratio_label)
        info_layout.addLayout(form)

        self.case_table = QTableWidget(0, 5)
        self.case_table.setHorizontalHeaderLabels(["ID", "时间", "类别", "置信度", "图像"])
        self.case_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        info_layout.addWidget(QLabel("历史病例"))
        info_layout.addWidget(self.case_table)
        disclaimer = QLabel(DISCLAIMER)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #FFCC80;")
        info_layout.addWidget(disclaimer)
        main.addWidget(info_group)

        chat_group = QGroupBox("Agent 对话与报告")
        chat_layout = QVBoxLayout(chat_group)
        self.chat_text = QTextEdit()
        self.chat_text.setReadOnly(True)
        chat_layout.addWidget(self.chat_text)
        chat_input_layout = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("例如：分析这张 MRI / 生成报告 / 查询最近病例")
        send_btn = QPushButton("发送")
        send_btn.clicked.connect(self.send_message)
        report_btn = QPushButton("显示报告")
        report_btn.clicked.connect(self.show_report)
        chat_input_layout.addWidget(self.chat_input)
        chat_input_layout.addWidget(send_btn)
        chat_input_layout.addWidget(report_btn)
        chat_layout.addLayout(chat_input_layout)
        main.addWidget(chat_group)

        main.setStretchFactor(0, 2)
        main.setStretchFactor(1, 2)
        main.setStretchFactor(2, 3)
        layout.addWidget(main, 1)

    def upload_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 MRI 图像",
            "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp)",
        )
        if not path:
            return
        self.image_path = Path(path)
        self.original_view.set_image_path(self.image_path)
        self.result_view._scene.clear()
        self.chat_text.append(f"已选择图像: {self.image_path}")

    def analyze_image(self) -> None:
        if self.image_path is None:
            self.chat_text.append("请先上传图像。")
            return
        output = self.agent.chat("分析这张 MRI 图像", self.image_path)
        if "visualized_image" in output:
            self.result_view.set_pil(output["visualized_image"])
        self._update_metrics(output.get("metrics"))
        self.chat_text.append(f"Agent:\n{output.get('message', '')}\n")

    def send_message(self) -> None:
        message = self.chat_input.text().strip()
        if not message:
            return
        self.chat_input.clear()
        self.chat_text.append(f"用户: {message}")
        output = self.agent.chat(message, self.image_path)
        if "visualized_image" in output:
            self.result_view.set_pil(output["visualized_image"])
        self._update_metrics(output.get("metrics"))
        self.chat_text.append(f"Agent:\n{output.get('message', '')}\n")

    def show_report(self) -> None:
        self.chat_text.append(f"报告:\n{self.agent.generate_report()}\n")

    def save_case(self) -> None:
        self.chat_text.append(self.agent.save_case())
        self._refresh_cases()

    def query_history(self) -> None:
        self.chat_text.append(f"历史病例:\n{self.agent.query_history()}\n")
        self._refresh_cases()

    def evaluate_model(self) -> None:
        self.chat_text.append(f"模型评估:\n{self.agent.evaluate_model()}\n")

    def _update_metrics(self, metrics: dict | None) -> None:
        if not metrics:
            return
        self.count_label.setText(str(metrics.get("count", 0)))
        detections = metrics.get("detections") or []
        if not detections:
            self.type_label.setText("未检测到明显目标")
            self.conf_label.setText("-")
            self.box_label.setText("-")
            self.area_label.setText("-")
            self.ratio_label.setText("-")
            return
        first = detections[0]
        self.type_label.setText(str(first.get("label", "-")))
        confidence = first.get("confidence")
        self.conf_label.setText(f"{confidence:.2%}" if isinstance(confidence, float) else "-")
        self.box_label.setText(str(first.get("box", "-")))
        self.area_label.setText(str(first.get("mask_area") or "-"))
        mask_ratio = first.get("mask_ratio")
        self.ratio_label.setText(f"{mask_ratio:.2%}" if isinstance(mask_ratio, float) else "-")

    def _refresh_cases(self) -> None:
        cases = self.agent.memory.recent_cases()
        self.case_table.setRowCount(0)
        for case in cases:
            row = self.case_table.rowCount()
            self.case_table.insertRow(row)
            confidence = case.get("confidence")
            confidence_text = f"{confidence:.2%}" if isinstance(confidence, float) else "-"
            values = [
                case.get("id"),
                case.get("created_at"),
                case.get("tumor_type") or "-",
                confidence_text,
                Path(case.get("image_path", "")).name,
            ]
            for col, value in enumerate(values):
                self.case_table.setItem(row, col, QTableWidgetItem(str(value)))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AgentWindow()
    window.show()
    sys.exit(app.exec_())
