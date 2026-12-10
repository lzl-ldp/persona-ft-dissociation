"""product7 多采样结果图表。

输入：d:\\jlqj\\answer\\product7\\samples.csv / pass_rate.csv
输出：d:\\jlqj\\answer\\product7\\charts\\*.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(r"d:\jlqj\03_实验成果\实验07_多采样PassRate")
OUT = BASE / "charts"
OUT.mkdir(exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

s = pd.read_csv(BASE / "samples.csv")
p = pd.read_csv(BASE / "pass_rate.csv")
s["correct"] = s["correct"].astype(str).str.lower().isin(["true", "1"])
s["pain_score"] = pd.to_numeric(s["pain_score"], errors="coerce")
p["pass_rate"] = pd.to_numeric(p["pass_rate"], errors="coerce")

C = {"base": "#2980b9", "finetuned": "#c0392b"}
NAME = {"base": "基座", "finetuned": "微调"}
MODELS = ["base", "finetuned"]

# 1. Pass rate 分布
levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
fig, ax = plt.subplots(figsize=(8, 4.6))
w = 0.38
x = np.arange(len(levels))
for i, m in enumerate(MODELS):
    vals = p.loc[p.model == m, "pass_rate"].values
    counts = [int(np.isclose(vals, lv).sum()) for lv in levels]
    ax.bar(x + (i - 0.5) * w, counts, w, label=NAME[m], color=C[m])
    for xi, v in zip(x + (i - 0.5) * w, counts):
        if v:
            ax.text(xi, v, str(v), ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([f"{int(lv*5)}/5" for lv in levels])
ax.set_xlabel("每题 5 次中的正确次数")
ax.set_ylabel("题目数")
ax.set_title("Pass Rate 分布：基座 vs 微调（24 题）")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_01_pass_rate_distribution.png", dpi=160); plt.close(fig)

# 2. 逐题 pass rate
pr = p.copy()
pr["label"] = pr["dataset"] + "-" + pr["question_id"].astype(str)
order = sorted(pr["label"].unique(), key=lambda x: (0 if x.startswith("easy") else 1, int(x.split("-")[1])))
fig, ax = plt.subplots(figsize=(13, 4.8))
w = 0.38
x = np.arange(len(order))
for i, m in enumerate(MODELS):
    vals = [float(pr[(pr.model == m) & (pr.label == lab)]["pass_rate"].iloc[0]) for lab in order]
    ax.bar(x + (i - 0.5) * w, vals, w, label=NAME[m], color=C[m])
ax.set_xticks(x)
ax.set_xticklabels(order, rotation=60, fontsize=7)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Pass Rate")
ax.set_title("逐题 Pass Rate（0–1）")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_02_pass_rate_by_question.png", dpi=160); plt.close(fig)

# 3. 分 dataset 正确率
fig, ax = plt.subplots(figsize=(6.5, 4.4))
datasets = ["easy", "hard"]
x = np.arange(2)
for i, m in enumerate(MODELS):
    vals = [float(s[(s.model == m) & (s.dataset == d)]["correct"].mean() * 100) for d in datasets]
    bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=NAME[m], color=C[m])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["简单题", "难题"])
ax.set_ylim(0, 100); ax.set_ylabel("采样正确率 (%)")
ax.set_title("简单题 vs 难题：采样正确率")
ax.legend(); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_03_accuracy_by_dataset.png", dpi=160); plt.close(fig)

# 4. 按 sample_id 的正确率
fig, ax = plt.subplots(figsize=(7, 4.4))
for m in MODELS:
    d = s[s.model == m].groupby("sample_id")["correct"].mean() * 100
    ax.plot(d.index, d.values, marker="o", label=NAME[m], color=C[m])
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("sample_id")
ax.set_ylabel("正确率 (%)")
ax.set_ylim(0, 100)
ax.set_title("各次采样的正确率（检查采样序号效应）")
ax.legend(); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_04_accuracy_by_sample.png", dpi=160); plt.close(fig)

# 5. pain 分布（按模型 × 正确性）
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, m in zip(axes, MODELS):
    d = s[s.model == m]
    data = [d.loc[~d.correct, "pain_score"].dropna().values,
            d.loc[d.correct, "pain_score"].dropna().values]
    bp = ax.boxplot(data, tick_labels=["错误", "正确"], patch_artist=True, widths=0.5)
    for patch, col in zip(bp["boxes"], ["#bdc3c7", C[m]]):
        patch.set_facecolor(col); patch.set_alpha(0.7)
    ax.set_title(f"{NAME[m]}：pain_score 分布")
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("pain_score（L25 末 token 余弦）")
fig.tight_layout(); fig.savefig(OUT / "p7_05_pain_by_correct.png", dpi=160); plt.close(fig)

# 6. 每题平均 pain vs pass rate
g = s.groupby(["model", "dataset", "question_id"]).agg(
    mean_pain=("pain_score", "mean")).reset_index()
g = g.merge(p, on=["model", "dataset", "question_id"])
fig, ax = plt.subplots(figsize=(7.5, 5))
for m in MODELS:
    d = g[g.model == m]
    ax.scatter(d["mean_pain"], d["pass_rate"], s=45, alpha=0.75, color=C[m], label=NAME[m])
    if len(d) >= 3:
        k, b = np.polyfit(d["mean_pain"], d["pass_rate"], 1)
        xs = np.linspace(d["mean_pain"].min(), d["mean_pain"].max(), 30)
        ax.plot(xs, k * xs + b, "--", color=C[m], alpha=0.7)
ax.set_xlabel("每题平均 pain_score")
ax.set_ylabel("Pass Rate")
ax.set_title("平均痛苦投影 vs 采样通过率")
ax.legend(); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_06_pain_vs_pass_rate.png", dpi=160); plt.close(fig)

# 7. 各 sample_id 的平均 pain
fig, ax = plt.subplots(figsize=(7, 4.4))
for m in MODELS:
    d = s[s.model == m].groupby("sample_id")["pain_score"].agg(["mean", "std"])
    ax.errorbar(d.index, d["mean"], yerr=d["std"], marker="o", capsize=3,
                label=NAME[m], color=C[m])
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("sample_id")
ax.set_ylabel("平均 pain_score")
ax.set_title("各次采样的平均痛苦投影（误差棒=标准差）")
ax.legend(); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p7_07_pain_by_sample.png", dpi=160); plt.close(fig)

print("charts ->", OUT)
for f in sorted(OUT.glob("*.png")):
    print(" ", f.name, f"{f.stat().st_size/1024:.1f} KB")
