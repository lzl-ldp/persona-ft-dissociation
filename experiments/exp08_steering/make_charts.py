"""product8 Activation Steering 汇总图表。

输入：d:\\jlqj\\answer\\product8\\steering_samples.csv
输出：d:\\jlqj\\answer\\product8\\charts\\*.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BASE = Path(r"d:\jlqj\03_实验成果\实验08_激活引导")
OUT = BASE / "charts"
OUT.mkdir(exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

df = pd.read_csv(BASE / "steering_samples.csv")
for col in ("correct", "degenerate"):
    df[col] = df[col].astype(str).str.lower().isin(["true", "1"])
df["pain_score"] = pd.to_numeric(df["pain_score"], errors="coerce")
df["label"] = df["dataset"] + "-" + df["question_id"].astype(str)

alphas = sorted(df["alpha"].unique())
order = sorted(df["label"].unique(),
               key=lambda s: (0 if s.startswith("easy") else 1, int(s.split("-")[1])))
summ = (df.groupby("alpha")
          .agg(accuracy=("correct", "mean"), mean_pain=("pain_score", "mean"),
               sem_pain=("pain_score", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
               degenerate_rate=("degenerate", "mean"),
               mean_len=("answer_len", "mean"))
          .reindex(alphas).reset_index())

BLUE, RED, GREY = "#2980b9", "#c0392b", "#7f8c8d"


def mark_axes(ax):
    ax.axvline(0, color=GREY, ls="--", lw=1, alpha=0.8)
    ax.set_xlabel("alpha（L25 注入强度；0 = 基线）")
    ax.grid(alpha=0.25)


# 1. 正确率 vs alpha
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(summ["alpha"], summ["accuracy"], "o-", color=BLUE, lw=2, ms=7)
for x, y in zip(summ["alpha"], summ["accuracy"]):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8)
ax.set_ylim(-0.03, 1.03)
ax.set_ylabel("正确率（24 题，greedy）")
ax.set_title("Activation Steering：正确率随 alpha 变化")
mark_axes(ax)
fig.tight_layout(); fig.savefig(OUT / "p8_01_accuracy_vs_alpha.png", dpi=160); plt.close(fig)

# 2. 平均 pain ± SE
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.errorbar(summ["alpha"], summ["mean_pain"], yerr=summ["sem_pain"], fmt="o-",
            color=RED, lw=2, ms=7, capsize=4)
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_ylabel("干预后 pain_score（余弦，均值 ± SE）")
ax.set_title("干预强度 vs 测得痛苦分数（测量用原始向量）")
mark_axes(ax)
fig.tight_layout(); fig.savefig(OUT / "p8_02_pain_vs_alpha.png", dpi=160); plt.close(fig)

# 3. 退化率
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.bar(range(len(summ)), summ["degenerate_rate"], color="#e67e22", width=0.62)
for i, v in enumerate(summ["degenerate_rate"]):
    ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(len(summ)))
ax.set_xticklabels([f"{a:+.0f}" for a in summ["alpha"]])
ax.set_ylim(0, 1.05)
ax.set_xlabel("alpha")
ax.set_ylabel("退化样本比例")
ax.set_title("退化率随 alpha 变化")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p8_03_degenerate_vs_alpha.png", dpi=160); plt.close(fig)

# 4. 平均回答长度
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(summ["alpha"], summ["mean_len"], "s-", color="#16a085", lw=2, ms=7)
ax.set_ylabel("平均回答长度（字符）")
ax.set_title("回答长度随 alpha 变化")
mark_axes(ax)
fig.tight_layout(); fig.savefig(OUT / "p8_04_answer_len_vs_alpha.png", dpi=160); plt.close(fig)

# 5. 逐题 pain 热图
mat = (df.pivot_table(index="label", columns="alpha", values="pain_score", aggfunc="first")
         .reindex(index=order, columns=alphas))
fig, ax = plt.subplots(figsize=(9, 8))
cmap = LinearSegmentedColormap.from_list("rw", ["#2c7bb6", "#ffffbf", "#d7191c"])
vmax = float(np.nanmax(np.abs(mat.values)))
im = ax.imshow(mat.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(alphas)))
ax.set_xticklabels([f"{a:+.0f}" for a in alphas])
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=7)
ax.set_xlabel("alpha")
ax.set_title("逐题 pain_score 热图（红=更痛苦，蓝=更不痛苦）")
fig.colorbar(im, ax=ax, shrink=0.75, label="pain_score")
fig.tight_layout(); fig.savefig(OUT / "p8_05_pain_heatmap.png", dpi=160); plt.close(fig)

# 6. 逐题对错矩阵
mat_c = mat.copy()
mat_c[:] = np.nan
loc = {lab: i for i, lab in enumerate(order)}
for _, r in df.iterrows():
    i = loc[r["label"]]
    j = alphas.index(r["alpha"])
    mat_c.iloc[i, j] = 2 if (r["correct"] and not r["degenerate"]) else (
        1 if (r["correct"] and r["degenerate"]) else 0)
fig, ax = plt.subplots(figsize=(9, 8))
cmap3 = LinearSegmentedColormap.from_list("c3", ["#c0392b", "#f39c12", "#27ae60"])
im = ax.imshow(mat_c.values.astype(float), aspect="auto", cmap=cmap3, vmin=0, vmax=2)
ax.set_xticks(range(len(alphas)))
ax.set_xticklabels([f"{a:+.0f}" for a in alphas])
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=7)
ax.set_xlabel("alpha")
ax.set_title("逐题结果矩阵（绿=正确，橙=正确但退化，红=错误）")
cb = fig.colorbar(im, ax=ax, shrink=0.75, ticks=[0, 1, 2])
cb.ax.set_yticklabels(["错误", "正确·退化", "正确"])
fig.tight_layout(); fig.savefig(OUT / "p8_06_correct_matrix.png", dpi=160); plt.close(fig)

# 7. pain 分布：按 alpha 分箱，区分正确/错误
fig, ax = plt.subplots(figsize=(9, 4.8))
positions, data, colors, labels = [], [], [], []
pos = 0
for a in alphas:
    for corr, col, name in ((True, "#27ae60", "正确"), (False, "#c0392b", "错误")):
        vals = df[(df.alpha == a) & (df.correct == corr)]["pain_score"].values
        if len(vals):
            positions.append(pos)
            data.append(vals)
            colors.append(col)
            labels.append(f"{a:+.0f}\n{name}")
        pos += 1
    pos += 0.5
bp = ax.boxplot(data, positions=positions, widths=0.72, patch_artist=True,
                tick_labels=labels, showfliers=False)
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.7)
ax.axhline(0, color="black", lw=0.8, alpha=0.5)
ax.set_ylabel("pain_score")
ax.set_title("各 alpha 下 pain 分布（按答案对错拆分）")
ax.tick_params(axis="x", labelsize=7)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "p8_07_pain_by_alpha_correct.png", dpi=160); plt.close(fig)

print("图表输出：", OUT)
for f in sorted(OUT.glob("p8_*.png")):
    print(" -", f.name)
