"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): main_ui.py
描述 (Description): 基于 PyQt 的桌面端综合展示主入口 (人机交互核心)。
"""
import sys
from pathlib import Path
# Add project root to sys.path
__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))

import os
import cv2
import torch
import datetime
from html import escape
from PIL import Image

from PyQt5.QtWidgets import (QApplication, QComboBox, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QFileDialog,
                             QTextEdit, QFrame, QGridLayout)
from PyQt5.QtGui import QPixmap, QImage, QFont, QTextCursor
from PyQt5.QtCore import Qt
from configs.path_config import UI_VIT_CHECKPOINTS, get_latest_yolo_best
from src.vit_inference import load_vit_checkpoint, vit_transform
from src.tfds_detection import load_yolo_checkpoint, yolo_detections
from src.wear_geometry import analyze_detections


class BrakeShoeMonitor(QMainWindow):
    """
    列车闸瓦智能监测终端（主窗口类）
    基于 PyQt5 实现。加载图像、检测闸瓦 ROI 并显示无量纲回归输出。
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TFDS 列车闸瓦磨耗监测")
        self.resize(1200, 800)
        
        # ====== 核心样式表 (QSS) ======
        self.setStyleSheet("""
            QMainWindow { background-color: #0d1117; }
            QLabel { color: #c9d1d9; font-family: 'Segoe UI', 'Microsoft YaHei'; }
            QPushButton { background-color: #238636; color: white; border: 1px solid #2ea043; border-radius: 5px; padding: 10px; font-weight: bold; font-size: 14px; }
            QPushButton:hover { background-color: #2ea043; }
            QPushButton:pressed { background-color: #1f6f2e; }
            QFrame#panel { background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; }
            QTextEdit { background-color: #010409; color: #00ff00; font-family: 'Consolas', 'Courier New'; font-size: 12px; border: 1px solid #30363d; }
        """)

        self.current_image_path = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_model = None
        self.vit_model = None

        self.init_ui()
        self.log_info("系统初始化完成。")
        
        self.weight_selector.currentTextChanged.connect(self.load_models)
        self.load_models(self.weight_selector.currentText())

    def load_models(self, source):
        checkpoint = UI_VIT_CHECKPOINTS[source]
        self.btn_detect.setEnabled(False)
        self.vit_model = None
        self.val_thickness.setText("--")
        self.val_action.setText("--")
        self.weight_file.setText(checkpoint.name)
        try:
            if self.yolo_model is None:
                self.yolo_model = load_yolo_checkpoint(get_latest_yolo_best())
            self.vit_transforms = vit_transform()
            self.vit_model = load_vit_checkpoint(checkpoint, self.device)
        except Exception as exc:
            self.val_status.setText("不可评估 · 模型加载失败")
            self.log_info(str(exc), color="#f85149")
        else:
            self.btn_detect.setEnabled(True)
            self.val_status.setText("待评估" if self.current_image_path else "待机中")
            self.log_info(f"已加载 ViT 检查点 · {source} · {checkpoint.name}")

    def init_ui(self):
        # ... (此处 UI 布局代码与上一版完全一致，为了节省篇幅略过冗余构建代码，直接看核心逻辑)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left_layout = QVBoxLayout(left_panel)
        
        title_label = QLabel("📷 轨旁TFDS实时监控流")
        title_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        self.image_label = QLabel("等待视频信号接入...")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000000; border: 2px dashed #30363d;")
        self.image_label.setMinimumSize(700, 600)

        btn_layout = QHBoxLayout()
        self.btn_load_img = QPushButton("📁 接入抓拍图像")
        self.btn_load_img.clicked.connect(self.load_image)
        self.btn_detect = QPushButton("🚀 启动端到端智能分析")
        self.btn_detect.clicked.connect(self.run_detection)
        btn_layout.addWidget(self.btn_load_img)
        btn_layout.addWidget(self.btn_detect)

        left_layout.addWidget(title_label)
        left_layout.addWidget(self.image_label, stretch=1)
        left_layout.addLayout(btn_layout)

        right_panel = QWidget()
        right_panel.setFixedWidth(400)
        right_layout = QVBoxLayout(right_panel)

        dash_frame = QFrame()
        dash_frame.setObjectName("panel")
        dash_layout = QVBoxLayout(dash_frame)
        dash_title = QLabel("📊 闸瓦评估")
        dash_title.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        
        grid = QGridLayout()
        self.val_thickness = QLabel("--")
        self.val_thickness.setFont(QFont("Consolas", 24, QFont.Bold))
        self.val_status = QLabel("待机中")
        self.val_status.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        self.val_action = QLabel("--")
        self.val_action.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))

        grid.addWidget(QLabel("ViT 相对厚度输出（无量纲）"), 0, 0)
        grid.addWidget(self.val_thickness, 1, 0)
        grid.addWidget(QLabel("评估状态"), 2, 0)
        grid.addWidget(self.val_status, 3, 0)
        grid.addWidget(QLabel("厚度标定"), 4, 0)
        grid.addWidget(self.val_action, 5, 0)

        dash_layout.addWidget(dash_title)
        self.weight_selector = QComboBox()
        self.weight_selector.addItems(list(UI_VIT_CHECKPOINTS))
        self.weight_file = QLabel()
        dash_layout.addWidget(QLabel("ViT 回归权重"))
        dash_layout.addWidget(self.weight_selector)
        dash_layout.addWidget(self.weight_file)
        dash_layout.addLayout(grid)
        dash_layout.addStretch()

        log_frame = QFrame()
        log_frame.setObjectName("panel")
        log_layout = QVBoxLayout(log_frame)
        self.log_console = QTextEdit()
        self.log_console.setReadOnly(True)
        log_layout.addWidget(QLabel("💻 运行日志终端"))
        log_layout.addWidget(self.log_console)

        right_layout.addWidget(dash_frame, stretch=2)
        right_layout.addWidget(log_frame, stretch=3)
        main_layout.addWidget(left_panel, stretch=7)
        main_layout.addWidget(right_panel, stretch=3)

    def log_info(self, message, color="#00ff00"):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_console.append(f'<span style="color: #8b949e;">[{timestamp}]</span> <span style="color: {color};">{escape(message)}</span>')
        self.log_console.moveCursor(QTextCursor.End)
        QApplication.processEvents()

    def load_image(self):
        fileName, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "Images (*.png *.jpeg *.jpg)")
        if fileName:
            frame = cv2.imread(fileName)
            self.current_image_path = fileName if frame is not None else None
            status = "待评估" if frame is not None else "不可评估 · 图像读取失败"
            if frame is not None and not self.btn_detect.isEnabled():
                status = "不可评估 · 模型加载失败"
            self.update_dashboard(None, status)
            if frame is None:
                self.image_label.setText("图像读取失败")
                return
            self.log_info(f"成功接入图像源: {os.path.basename(fileName)}")
            self.show_image_on_label(frame)
            
    def show_image_on_label(self, cv_img):
        # 将 cv2 的 BGR 转为 RGB 显示
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qimg = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    # ==================== 2. 端到端多模态双网络级联推理 ====================
    def run_detection(self):
        if self.yolo_model is None or self.vit_model is None:
            self.log_info("[ERROR] 模型未成功加载，无法执行推理！", color="#ff7b72")
            return
        if not self.current_image_path:
            self.log_info("[ERROR] 信号丢失，请先加载图像！", color="#ff7b72")
            return

        self.log_info("-" * 30)
        self.log_info(">>> 启动边缘端AI推理引擎...", color="#58a6ff")
        
        # 步骤 A: 读取原始图像
        cv_img = cv2.imread(self.current_image_path)
        if cv_img is None:
            self.update_dashboard(None, "不可评估 · 图像读取失败")
            self.log_info("[ERROR] 图像读取失败！", color="#ff7b72")
            return
            
        try:
            result = self.yolo_model.predict(source=cv_img, conf=0.15, verbose=False)[0]
            geometry = analyze_detections(yolo_detections(result), (cv_img.shape[1], cv_img.shape[0]))
            self.show_image_on_label(result.plot())
            if geometry.roi is None:
                self.update_dashboard(None, f"不可评估 · {geometry.reason}")
                return
            x1, y1, x2, y2 = geometry.roi
            roi = cv_img[y1:y2, x1:x2]
            image = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            tensor = self.vit_transforms(image).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                score = self.vit_model(tensor).item()
            if not 0 <= score <= 1:
                raise ValueError("模型输出超出有效区间 [0, 1]")
        except (RuntimeError, ValueError) as exc:
            self.update_dashboard(None, "不可评估 · 推理失败")
            self.log_info(str(exc), color="#f85149")
            return
        status = "已计算" if geometry.score is not None else f"待复核 · {geometry.reason}"
        self.update_dashboard(score, status)

    def update_dashboard(self, score, status):
        self.val_thickness.setText(f"{score:.4f}" if score is not None else "--")
        self.val_status.setText(status)
        self.val_action.setText("需实测标定后换算")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = BrakeShoeMonitor()
    window.show()
    sys.exit(app.exec_())
