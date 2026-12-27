"""通用指标与 IO 工具。"""
import json
import os

import numpy as np

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 中文字体候选: 按 系统常见程度 排序, 取本机已安装的第一个
CJK_FONTS = ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
             "Source Han Sans SC", "WenQuanYi Micro Hei", "Arial Unicode MS")


def setup_fonts():
    """让图表里的中文在各平台都能正常显示(取本机已装的中文字体, 缺字体时退回 DejaVu Sans)。"""
    from matplotlib import font_manager, rcParams
    have = {f.name for f in font_manager.fontManager.ttflist}
    picked = [n for n in CJK_FONTS if n in have]
    rcParams["font.sans-serif"] = picked + ["DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False       # 中文环境下负号不显示成方块
    return picked


def dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return os.path.join(REPORT_DIR, f"{name}.json")


def save_md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.join(REPORT_DIR, f"{name}.md")


def macro_f1(y, p):
    f1s = []
    for c in sorted(set(list(y) + list(p))):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"accuracy": round(float((y == p).mean()), 4),
            "macro_f1": round(macro_f1(y, p), 4)}


def per_class_report(y, p, labels):
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for c in labels:
        yc, pc = (y == c), (p == c)
        tp = int((yc & pc).sum())
        fp = int((~yc & pc).sum())
        fn = int((yc & ~pc).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"label": c, "precision": round(prec, 4),
                     "recall": round(rec, 4), "f1": round(f1, 4),
                     "support": int(yc.sum())})
    return rows


def pct(arr, q):
    return float(np.percentile(np.asarray(arr, dtype=float), q))
