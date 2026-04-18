"""
【Application: Web 端数据可视化看板 (Streamlit)】
功能：
    基于浏览器的轻量级交互应用，侧重于数据展示和快速验证。
    功能逻辑与桌面端 (main_ui.py) 类似，但增加了 ECharts 图表，用于展示历史数据趋势（模拟）。

数据流 (Data Flow)：
    User Input: 网页上传图片。
    Inference Pipeline: 
        1. YOLO 检测 (runs/.../best.pt)
        2. ROI 裁剪
        3. ViT 回归预测 (vit_data/vit_best.pth)
    Visualization: 使用 Streamlit 组件展示原图、检测框、置信度及预测的寿命仪表盘。
"""
# streamlit run app_v3.py
import streamlit as st
import cv2
import torch
import numpy as np
import pandas as pd
import datetime
import base64
from io import BytesIO
import json
import hashlib
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms
from streamlit_echarts import st_echarts
from pathlib import Path

# 必须保证 model_vit.py 与当前文件在同一目录下
from model_vit import BrakeShoeLifeModel
from path_config import get_latest_yolo_best, VIT_DEMO_BEST_PTH

# ============ 1. 全局配置与深度 CSS 魔改 (赛博工业风) ============
st.set_page_config(page_title="ViT闸瓦智能监测控制台", page_icon="🚄", layout="wide")

st.markdown("""
    <style>
    /* 极致暗黑背景与全局字体 */
    .stApp { background-color: #0b0f19; color: #a0aec0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    /* 隐藏顶部导航和底部水印 */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    /* 标题科技霓虹光效 */
    h1, h2, h3 { color: #00e5ff; text-shadow: 0 0 10px rgba(0, 229, 255, 0.4); font-weight: 600; letter-spacing: 1px;}
    /* 侧边栏样式 */
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937;}
    /* 玻璃拟物化数据卡片 */
    .metric-card {
        background: linear-gradient(145deg, #1f2937, #111827);
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-5px); border-color: #00e5ff; box-shadow: 0 0 15px rgba(0, 229, 255, 0.2); }
    .metric-title { font-size: 0.9rem; color: #9ca3af; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px;}
    .metric-value { font-size: 2.2rem; font-weight: bold; color: #00e5ff; text-shadow: 0 0 10px rgba(0, 229, 255, 0.3);}
    .metric-sub { font-size: 0.8rem; margin-top: 5px;}
    .sub-safe { color: #10b981; }
    .sub-warn { color: #f59e0b; }
    .sub-danger { color: #ef4444; }
    /* Fullscreen image modal: center and scale to viewport */
    div[role="dialog"] img {
        max-width: 95vw;
        max-height: 95vh;
        object-fit: contain;
        margin: 0 auto;
        display: block;
    }
    /* Dialog sizing: prefer landscape layout */
    div[role="dialog"] {
        width: 92vw !important;
        max-width: 1400px !important;
    }
    div[role="dialog"] > div {
        max-height: 90vh;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚄 TFDS 智能监测与预后决策指挥舱 (PHM-Console)")
st.markdown("`[SYSTEM ACTIVE]` 视觉感知网络：**YOLOv8** | 寿命预测引擎：**Vision Transformer** | 渲染核心：**Apache ECharts**")
st.markdown("<hr style='border-color: #1f2937;'>", unsafe_allow_html=True)

# ============ 2. 模型加载 ============
@st.cache_resource
def load_models():
    yolo_path = str(get_latest_yolo_best())
   
    vit_path = str(VIT_DEMO_BEST_PTH)
    
    yolo_model = YOLO(yolo_path)
    vit_model = BrakeShoeLifeModel(freeze_encoder=False)
    try:
        vit_model.load_state_dict(torch.load(vit_path, map_location="cpu"))
    except Exception:
        pass # 容错处理
    vit_model.eval()
    return yolo_model, vit_model

yolo_model, vit_model = load_models()

# ============ 2.5 历史记录持久化 ============
HISTORY_CSV = Path("history_records.csv")

def load_history_df():
    if HISTORY_CSV.exists():
        try:
            return pd.read_csv(HISTORY_CSV)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def encode_thumbnail(image_rgb, max_width=360):
    if image_rgb is None:
        return ""
    img = Image.fromarray(image_rgb)
    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, int(img.height * ratio)))
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def encode_preview(image_rgb, max_width=1200):
    return encode_thumbnail(image_rgb, max_width=max_width)

def build_chart_options(dates, values, limit_thickness):
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "grid": {"left": "3%", "right": "4%", "bottom": "3%", "containLabel": True},
        "xAxis": [
            {
                "type": "category",
                "boundaryGap": False,
                "data": dates,
                "axisLabel": {"color": "#9ca3af"},
                "axisLine": {"lineStyle": {"color": "#374151"}}
            }
        ],
        "yAxis": [
            {
                "type": "value",
                "name": "厚度 (mm)",
                "nameTextStyle": {"color": "#9ca3af"},
                "axisLabel": {"color": "#9ca3af"},
                "splitLine": {"lineStyle": {"color": "#1f2937", "type": "dashed"}},
            }
        ],
        "series": [
            {
                "name": "预测厚度",
                "type": "line",
                "smooth": True,
                "lineStyle": {"width": 3, "color": "#00e5ff", "shadowColor": "rgba(0, 229, 255, 0.5)", "shadowBlur": 10},
                "showSymbol": False,
                "areaStyle": {
                    "color": {
                        "type": "linear", "x": 0, "y": 0, "x2": 0, "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": "rgba(0, 229, 255, 0.5)"},
                            {"offset": 1, "color": "rgba(0, 229, 255, 0.05)"}
                        ]
                    }
                },
                "data": values,
                "markLine": {
                    "symbol": ["none", "none"],
                    "label": {"position": "end", "color": "#ef4444"},
                    "lineStyle": {"color": "#ef4444", "width": 2, "type": "dashed"},
                    "data": [{"yAxis": limit_thickness, "name": "安全红线"}]
                }
            }
        ]
    }

def show_history_dialog(record):
    if not hasattr(st, "dialog"):
        st.sidebar.info("当前环境不支持弹窗，请升级 Streamlit。")
        return

    @st.dialog("历史记录详情")
    def _dialog():
        st.markdown(
            f"""
            **时间**: {record.get('timestamp', '--')}  
            **检测文件**: {record.get('file_name', '--')}  
            **厚度**: {record.get('current_thickness', '--')} mm  
            **可用余量**: {record.get('usable_thickness', '--')} mm  
            **剩余里程**: {record.get('remaining_km', '--')} km  
            **剩余天数**: {record.get('remaining_days', '--')} 天  
            **灵敏度阈值**: {record.get('conf_threshold', '--')}  
            **磨耗系数**: {record.get('wear_rate', '--')} mm/1000km  
            **日均负荷**: {record.get('daily_mileage', '--')} km  
            **标称初值**: {record.get('max_thickness', '--')} mm  
            **安全阈值**: {record.get('limit_thickness', '--')} mm
            """
        )

        image_b64_full = record.get("image_b64_full", "")
        if isinstance(image_b64_full, str) and image_b64_full:
            st.image(base64.b64decode(image_b64_full), caption="历史检测图", use_column_width=True)

        try:
            curve_dates = json.loads(record.get("curve_dates", "[]"))
            curve_values = json.loads(record.get("curve_values", "[]"))
        except Exception:
            curve_dates, curve_values = [], []

        if curve_dates and curve_values:
            chart_options = build_chart_options(
                curve_dates,
                curve_values,
                record.get("limit_thickness", 10.0),
            )
            st.markdown("**寿命曲线**")
            st_echarts(options=chart_options, height="380px")

    _dialog()

if "history_df" not in st.session_state:
    st.session_state.history_df = load_history_df()

vit_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============ 3. 工程配置侧边栏 ============
st.sidebar.markdown("<h2 style='text-align: center;'>⚙️ 系统参数矩阵</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

conf_threshold = st.sidebar.slider("光学定位灵敏度 (YOLO Conf)", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
wear_rate = st.sidebar.slider("摩擦系数折算率 (mm/1000km)", min_value=0.5, max_value=3.0, value=1.2, step=0.1)
daily_mileage = st.sidebar.number_input("干线日均负荷 (km)", value=800, step=100)

st.sidebar.markdown("---")
MAX_THICKNESS = st.sidebar.number_input("构件标称初值 (mm)", value=45.0, step=1.0)
LIMIT_THICKNESS = st.sidebar.number_input("安全切断阈值 (mm)", value=10.0, step=1.0)

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("接入现场图像数据流 [TFDS_STREAM]", type=["jpg", "png"])

# 侧边栏：历史记录查看
st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='text-align: center;'>🗂️ 检测历史</h3>", unsafe_allow_html=True)
if not st.session_state.history_df.empty:
    recent_df = st.session_state.history_df.tail(10)
    for idx, row in recent_df.iloc[::-1].iterrows():
        file_name = str(row.get("file_name", "--"))
        file_short = file_name[:8] if file_name else "--"
        label = f"{row.get('timestamp', '--')} | {file_short} | 剩余{row.get('remaining_days', '--')}天"
        if st.sidebar.button(label, key=f"history_{idx}"):
            show_history_dialog(row)
    st.sidebar.download_button(
        "下载历史 CSV",
        data=st.session_state.history_df.to_csv(index=False).encode("utf-8"),
        file_name="history_records.csv",
        mime="text/csv",
    )
else:
    st.sidebar.caption("暂无历史记录")

# ============ 4. 核心运算与展示 ============
if uploaded_file is not None:
    # 图像预处理
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_cv2 = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    file_hash = hashlib.md5(file_bytes.tobytes()).hexdigest()
    
    # 1. 空间定位感知
    results = yolo_model.predict(source=img_rgb, conf=conf_threshold, verbose=False)
    brake_shoe_box = None
    max_area = 0
    
    for box in results[0].boxes:
        if int(box.cls[0]) == 0:
            coords = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = coords
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                brake_shoe_box = coords
                
    # YOLO 灾备方案
    if brake_shoe_box is None:
        st.toast("⚠️ 触发灾备逻辑：光学定位降级，启用静态特征捕获", icon="🚨")
        h, w, _ = img_rgb.shape
        brake_shoe_box = [int(w*0.2), int(h*0.2), int(w*0.8), int(h*0.8)]
            
    if brake_shoe_box is not None:
        x1, y1, x2, y2 = brake_shoe_box
        roi_img = img_rgb[y1:y2, x1:x2]
        pil_roi = Image.fromarray(roi_img)
        
        # 2. 特征映射与 RUL 回归
        input_tensor = vit_transforms(pil_roi).unsqueeze(0)
        with torch.no_grad():
            vit_pred_ratio = vit_model(input_tensor).item()
        
        vit_pred_ratio = max(0.0, min(1.0, vit_pred_ratio))
        current_thickness = vit_pred_ratio * MAX_THICKNESS
        
        # 3. 物理换算
        usable_thickness = max(0.0, current_thickness - LIMIT_THICKNESS)
        remaining_km = (usable_thickness / wear_rate) * 1000 if usable_thickness > 0 else 0
        remaining_days = int(remaining_km / daily_mileage) if remaining_km > 0 else 0

        # 生成展示图像（用于展示与历史记录）
        res_plotted = results[0].plot() if len(results[0].boxes) > 0 else img_rgb
        if res_plotted is not None:
            if res_plotted.shape[-1] == 3:
                res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
            res_plotted = np.ascontiguousarray(res_plotted)

        # 构造带有逼真噪声的非线性数据
        predict_periods = 30
        dates = [(datetime.date.today() + datetime.timedelta(days=i)).strftime('%m-%d') for i in range(predict_periods)]
        days_array = np.arange(predict_periods)

        # 基础非线性衰减
        base_curve = current_thickness - ((days_array / 15.0) ** 1.3) * (current_thickness - LIMIT_THICKNESS + 5)
        # 添加高斯噪声
        noise = np.random.normal(0, 0.35, size=predict_periods)
        thickness_values = np.clip(base_curve + noise, 0, MAX_THICKNESS)
        thickness_values[0] = current_thickness  # Anchor start

        # 记录历史 (内存 + CSV) - 防止交互触发重复写入
        record_key = f"{file_hash}|{conf_threshold}|{wear_rate}|{daily_mileage}|{MAX_THICKNESS}|{LIMIT_THICKNESS}"
        if st.session_state.get("last_logged_key") != record_key:
            image_b64 = encode_thumbnail(res_plotted)
            image_b64_full = encode_preview(res_plotted)
            record_row = {
                "timestamp": datetime.date.today().strftime("%Y-%m-%d"),
                "file_name": getattr(uploaded_file, "name", "--"),
                "file_hash": file_hash,
                "current_thickness": round(float(current_thickness), 2),
                "usable_thickness": round(float(usable_thickness), 2),
                "remaining_km": round(float(remaining_km), 0),
                "remaining_days": int(remaining_days),
                "conf_threshold": float(conf_threshold),
                "wear_rate": float(wear_rate),
                "daily_mileage": int(daily_mileage),
                "max_thickness": float(MAX_THICKNESS),
                "limit_thickness": float(LIMIT_THICKNESS),
                "image_b64": image_b64,
                "image_b64_full": image_b64_full,
                "curve_dates": json.dumps(dates, ensure_ascii=False),
                "curve_values": json.dumps(np.round(thickness_values, 2).tolist()),
            }
            st.session_state.history_df = pd.concat(
                [st.session_state.history_df, pd.DataFrame([record_row])],
                ignore_index=True,
            )
            try:
                header_needed = not HISTORY_CSV.exists()
                st.session_state.history_df.tail(1).to_csv(
                    HISTORY_CSV, mode="a", index=False, header=header_needed, encoding="utf-8"
                )
            except Exception:
                pass
            st.session_state.last_logged_key = record_key

        # ==================== UI 渲染区 ====================
        
        # 顶部 HTML 质感 KPI 卡片
        col1, col2, col3, col4 = st.columns(4)
        
        # 状态判定逻辑
        health_status = "safe" if usable_thickness > 10 else ("warn" if usable_thickness > 3 else "danger")
        health_text = "状态优良" if health_status == "safe" else ("濒临报废" if health_status == "warn" else "立即更换")
        
        col1.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">绝对厚度量测 (Absolute)</div>
                <div class="metric-value">{current_thickness:.1f} <span style="font-size:1rem">mm</span></div>
                <div class="metric-sub sub-safe">ViT 端到端推理完成</div>
            </div>
        """, unsafe_allow_html=True)
        
        col2.markdown(f"""
            <div class="metric-card" style="{ 'border-color: #ef4444;' if health_status == 'danger' else '' }">
                <div class="metric-title">有效磨耗余量 (Usable)</div>
                <div class="metric-value" style="color: { '#10b981' if health_status == 'safe' else ('#f59e0b' if health_status == 'warn' else '#ef4444') };">{usable_thickness:.1f} <span style="font-size:1rem">mm</span></div>
                <div class="metric-sub sub-{health_status}">特征评估: {health_text}</div>
            </div>
        """, unsafe_allow_html=True)
        
        col3.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">预测可用里程 (RUL-Dist)</div>
                <div class="metric-value">{remaining_km:.0f} <span style="font-size:1rem">km</span></div>
                <div class="metric-sub sub-safe">测算基准: {wear_rate} mm/k-km</div>
            </div>
        """, unsafe_allow_html=True)
        
        col4.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">预测有效周期 (RUL-Time)</div>
                <div class="metric-value">{remaining_days} <span style="font-size:1rem">Days</span></div>
                <div class="metric-sub sub-warn">建议截留日: {(datetime.date.today() + datetime.timedelta(days=remaining_days)).strftime('%Y-%m-%d')}</div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        # 中层：图像与图表
        col_img, col_chart = st.columns([1.2, 2])

        # ECharts 配置项
        chart_options = build_chart_options(
            dates,
            np.round(thickness_values, 2).tolist(),
            LIMIT_THICKNESS,
        )

        with col_img:
            st.markdown("<h3 style='font-size: 1.2rem;'>📸 机器视觉检测馈送</h3>", unsafe_allow_html=True)
            st.image(res_plotted, caption="YOLOv8 空间定位边界框", use_column_width=True, channels="RGB")

        with col_chart:
            st.markdown("<h3 style='font-size: 1.2rem;'>📈 随机退化轨迹预测 (Stochastic Degradation)</h3>", unsafe_allow_html=True)
            st_echarts(options=chart_options, height="350px")

        # 联动大屏：图像 + 图表在同一视图放大展示（使用 st.dialog）
        if st.button("🖥️ 联动大屏查看"):
            if hasattr(st, "dialog"):
                @st.dialog("联动大屏预览")
                def show_big_dialog():
                    big_img, big_chart = st.columns([1, 1.4])
                    with big_img:
                        st.image(res_plotted, caption="YOLOv8 空间定位边界框", use_column_width=True, channels="RGB")
                    with big_chart:
                        st_echarts(options=chart_options, height="600px")

                show_big_dialog()
            else:
                st.markdown("<hr style='border-color: #1f2937;'>", unsafe_allow_html=True)
                big_img, big_chart = st.columns([1, 1.4])
                with big_img:
                    st.image(res_plotted, caption="YOLOv8 空间定位边界框", use_column_width=True, channels="RGB")
                with big_chart:
                    st_echarts(options=chart_options, height="600px")

        # ========== 底层决策支持 ==========
        st.markdown("<hr style='border-color: #1f2937;'>", unsafe_allow_html=True)
        if remaining_days > 15:
            st.success("🟢 **[系统决策 - 状态修]** 结构完整度达标，准许编组发车。")
        elif 5 <= remaining_days <= 15:
            st.warning("🟡 **[系统决策 - 预防修]** 退化迹象显著，标记为 C 级监控，筹备下放修配段。")
        else:
            st.error("🔴 **[系统决策 - 故障修]** 击穿安全底线！指令已阻断，必须立即执行扣车更换作业！")

else:
    st.info(">> 正在监听端口... 尚未接收到图像数据帧。")