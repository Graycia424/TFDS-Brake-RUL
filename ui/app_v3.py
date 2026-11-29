"""Streamlit display for synthetic cases and explicitly loaded TFDS models."""

import datetime
import sys
from math import isfinite
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw
from streamlit_echarts import st_echarts

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.path_config import UI_VIT_CHECKPOINTS, get_latest_yolo_best
from examples.synthetic_label_demo import CASES
from src.vit_inference import load_vit_checkpoint, vit_transform
from src.tfds_detection import load_yolo_checkpoint, yolo_detections
from src.wear_geometry import analyze_detections

REASONS = {
    "shoe_not_detected": "闸瓦未检出",
    "invalid_roi": "闸瓦框不能形成有效裁剪",
    "ambiguous_shoe": "多个闸瓦框面积相同，实例归属不明确",
    "mark_missing": "磨耗标线未检出",
    "mark_outside_roi": "磨耗标线不在所选闸瓦框内",
    "ambiguous_mark": "磨耗标线归属不明确",
}


@st.cache_resource
def load_detector(path, modified):
    return load_yolo_checkpoint(path)


@st.cache_resource
def load_regressor(path, modified):
    return load_vit_checkpoint(path)


def mark_image(image, result):
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    if result.roi is not None:
        draw.rectangle(result.roi, outline="#26d4bc", width=4)
    if result.mark_center is not None:
        x, y = result.mark_center
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#f3bc61")
    return preview


def show_geometry(image, result):
    frame, roi = st.columns((2, 1))
    frame.image(mark_image(image, result), caption="原图 · 闸瓦定位与标线中心", use_column_width=True)
    if result.roi is None:
        st.warning(f"不可评估 · {REASONS[result.reason]}")
        return False
    roi.image(image.crop(result.roi), caption="闸瓦 ROI", use_column_width=True)
    if result.score is None:
        st.warning(f"待复核 · {REASONS[result.reason]} · 已保留闸瓦 ROI")
    else:
        st.metric("几何分数（无量纲）", f"{result.score:.4f}")
        st.caption(f"标线中心距较近边 {result.edge_distance_px:g} px，按所选闸瓦框宽归一化。")
    return True


def demo():
    names = {"标线清晰": "clear", "标线遮挡": "occluded", "闸瓦未检出": "missed"}
    case = st.sidebar.selectbox("合成工况", list(names), key="synthetic_case")
    st.info("合成演示 · 检测框来自预置坐标，厚度和寿命曲线由情景参数生成。")
    with Image.open(ROOT / "examples" / "assets" / f"{names[case]}.jpg") as opened:
        image = opened.convert("RGB")
    detections, thickness = CASES[case]
    if not show_geometry(image, analyze_detections(detections, image.size)):
        return
    wear = st.sidebar.number_input("假设磨耗率（mm / 千公里）", min_value=0.1, value=1.2, step=0.1)
    daily = st.sidebar.number_input("假设日均里程（km）", min_value=1, value=800, step=100)
    limit = st.sidebar.number_input("情景厚度阈值（mm）", min_value=0.0, value=10.0, step=1.0)
    distance = max(0.0, thickness - limit) / wear * 1000
    columns = st.columns(3)
    columns[0].metric("模拟厚度", f"{thickness:g} mm")
    columns[1].metric("情景剩余里程", f"{distance:,.0f} km")
    columns[2].metric("情景剩余天数", f"{distance / daily:.1f} 天")
    st.subheader("情景磨耗曲线")
    days = list(range(31))
    st_echarts({
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "name": "天", "data": days},
        "yAxis": {"type": "value", "name": "模拟厚度（mm）"},
        "series": [
            {"type": "line", "name": "模拟厚度",
             "data": [round(max(0.0, thickness - day * daily * wear / 1000), 2) for day in days]},
            {"type": "line", "name": "情景阈值", "data": [limit] * len(days)},
        ],
    }, height="280px")


def inference():
    st.caption("上传图像后显示定位结果和无量纲模型输出。毫米厚度与寿命换算需经实测标定。")
    source = st.sidebar.selectbox("ViT 回归权重", list(UI_VIT_CHECKPOINTS), key="regression_weights")
    checkpoint = UI_VIT_CHECKPOINTS[source]
    st.sidebar.caption(f"检查点文件 · `{checkpoint.name}`")
    confidence = st.sidebar.slider("YOLO 检测置信度", 0.1, 0.9, 0.45, 0.05)
    uploaded = st.sidebar.file_uploader("上传现场图像", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("选择图像以运行检测。")
        return
    try:
        with Image.open(uploaded) as opened:
            image = opened.convert("RGB")
    except OSError:
        st.error("不可评估 · 图像无法解码。")
        return
    yolo = get_latest_yolo_best()
    try:
        detector = load_detector(yolo, yolo.stat().st_mtime_ns)
        boxes = yolo_detections(detector.predict(image, conf=confidence, verbose=False)[0])
    except Exception as exc:
        st.error(f"不可评估 · YOLO 检查点或检测失败（{yolo}）\n\n{exc}")
        return
    result = analyze_detections(boxes, image.size)
    if not show_geometry(image, result):
        return
    try:
        import torch

        model = load_regressor(checkpoint, checkpoint.stat().st_mtime_ns)
        tensor = vit_transform()(image.crop(result.roi)).unsqueeze(0)
        with torch.inference_mode():
            score = model(tensor).item()
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("模型输出超出有效区间 [0, 1]")
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"不可评估 · ViT 检查点或推理失败（{checkpoint}）\n\n{exc}")
        return
    st.metric("ViT 相对厚度输出（无量纲）", f"{score:.4f}")
    history = st.session_state.setdefault("score_history", {})
    history[(uploaded.file_id, confidence, checkpoint)] = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "filename": uploaded.name, "confidence": confidence, "model_score": score,
        "vit_weights": checkpoint.name, "vit_source": source,
        "geometry_score": result.score, "status": result.status,
    }


st.set_page_config(page_title="TFDS 闸瓦磨耗监测", layout="wide")
st.title("TFDS 闸瓦磨耗监测")
mode = st.sidebar.radio("运行模式", ("合成演示", "模型推理"), key="run_mode")
if mode == "合成演示":
    demo()
else:
    inference()
    history = st.session_state.get("score_history")
    if history:
        st.expander("本次会话推理记录").dataframe(list(history.values()))
    legacy = ROOT / "history_records.csv"
    if legacy.is_file():
        st.sidebar.download_button("下载旧版历史 CSV", legacy.read_bytes(),
                                   file_name=legacy.name, mime="text/csv")
