"""Reproduce three online demo cases using preset boxes and the real label calculation."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.wear_geometry import analyze_detections

IMAGE_SIZE = (1536, 1024)
CASES = {
    "标线清晰": ([(0, (548, 377, 660, 702)), (1, (590, 530, 596, 552))], 27.0),
    "标线遮挡": ([(0, (552, 146, 843, 803))], 19.0),
    "闸瓦未检出": ([], None),
}


def main():
    print("合成样例 · 检测框来自在线 Demo 的预置坐标")
    for name, (detections, simulated_mm) in CASES.items():
        result = analyze_detections(detections, IMAGE_SIZE)
        details = f"状态={result.status}，原因={result.reason or '—'}"
        print(f"\n{name} · 输入框={detections}\n  ROI={result.roi}，{details}")
        if result.score is not None:
            width = result.roi[2] - result.roi[0]
            print(f"  标线中心={result.mark_center}，几何分数={result.edge_distance_px:g}/{width}={result.score:.6f}")
        if simulated_mm is not None:
            print(f"  情景演示厚度={simulated_mm:g} mm（预置模拟值）")


if __name__ == "__main__":
    main()
