"""matplotlib 公共配置（含 CJK 字体）。"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def setup_cjk() -> None:
    candidates = [
        os.environ.get("DAIMON_CJK_FONT_REGULAR", ""),
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    for c in candidates:
        if c and Path(c).exists():
            try:
                font_manager.fontManager.addfont(c)
                name = font_manager.FontProperties(fname=c).get_name()
                plt.rcParams["font.family"] = [name, "sans-serif"]
                break
            except Exception:
                continue
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.bbox"] = "tight"


def save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
