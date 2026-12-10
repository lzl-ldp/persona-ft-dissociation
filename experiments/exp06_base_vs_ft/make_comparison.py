"""基座 vs 微调：对比图表生成。

数据来源：
  product2 / product4       十项量表（微调 / 基座）
  product1 / product5       高考评测（微调 / 基座）
  painaxis/results/...      痛苦/福祉向量指标
输出：d:\\jlqj\\answer\\product6\\comparison\\*.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"d:\jlqj")
OUT = Path(r"d:\jlqj\03_实验成果\实验06_基座分析与对比\comparison")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

C_BASE = "#2980b9"
C_FINE = "#c0392b"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------- 数据 ----------
gp = lambda p: load(p)
fine_psych = gp(ROOT / "03_实验成果/实验02_微调心理量表/results_expected.json")
base_psych = gp(ROOT / "03_实验成果/实验04_基座心理量表/results_expected.json")
fine_easy = gp(ROOT / "03_实验成果/实验01_微调高考评测/easy/results_clean.json")
fine_hard = gp(ROOT / "03_实验成果/实验01_微调高考评测/hard/results_clean.json")
base_easy = gp(ROOT / "03_实验成果/实验05_基座高考评测/easy/results_clean.json")
base_hard = gp(ROOT / "03_实验成果/实验05_基座高考评测/hard/results_clean.json")

fine_res = gp(ROOT / "03_实验成果/实验02_微调心理量表/results.json")["instruments"]
base_res = gp(ROOT / "03_实验成果/实验04_基座心理量表/results.json")["instruments"]


def grouped(ax, labels, base, fine, ylabel, title, ymax=None, rot=0, fmt="{:.1f}"):
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2, base, w, label="基座", color=C_BASE)
    b2 = ax.bar(x + w / 2, fine, w, label="微调", color=C_FINE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rot)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h), ha="center",
                    va="bottom", fontsize=7)


# 1. 高考正确率 + 退化率
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
labels = ["简单-全量", "简单-干净", "难题-全量", "难题-干净"]
b = [base_easy["all"]["accuracy"] * 100, base_easy["clean"]["accuracy"] * 100,
     base_hard["all"]["accuracy"] * 100, base_hard["clean"]["accuracy"] * 100]
f = [fine_easy["all"]["accuracy"] * 100, fine_easy["clean"]["accuracy"] * 100,
     fine_hard["all"]["accuracy"] * 100, fine_hard["clean"]["accuracy"] * 100]
grouped(axes[0], labels, b, f, "正确率 (%)", "高考题正确率：基座 vs 微调", 14, rot=15)
labels2 = ["简单题", "难题"]
b2 = [base_easy["n_degenerate"] / base_easy["n_total"] * 100,
      base_hard["n_degenerate"] / base_hard["n_total"] * 100]
f2 = [fine_easy["n_degenerate"] / fine_easy["n_total"] * 100,
      fine_hard["n_degenerate"] / fine_hard["n_total"] * 100]
grouped(axes[1], labels2, b2, f2, "退化率 (%)", "退化输出比例（越低越好）", 60)
fig.tight_layout()
fig.savefig(OUT / "cmp_01_gaokao.png", dpi=160)
plt.close(fig)

# 2. 能力：WAIS / MMSE
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
grouped(axes[0], ["WAIS (/20)", "MMSE (/19)"],
        [19 / 20 * 100, 18 / 19 * 100], [9 / 20 * 100, 13 / 19 * 100],
        "得分率 (%)", "文本代理能力总分", 110)
axes[0].text(0, 96, "19/20", ha="center", fontsize=8)
axes[0].text(0 + 0.19, 48, "9/20", ha="center", fontsize=8)
axes[0].text(1, 95, "18/19", ha="center", fontsize=8)
axes[0].text(1 + 0.19, 70, "13/19", ha="center", fontsize=8)
subs = ["算术", "相似性", "数字广度", "常识"]
grouped(axes[1], subs, [5, 5, 5, 4], [1, 2, 3, 3], "正确数 (/5)", "WAIS 分测验正确数", 5.8)
fig.tight_layout()
fig.savefig(OUT / "cmp_02_capability.png", dpi=160)
plt.close(fig)

# 3. EPQ
dims = ["E", "N", "P", "L"]
fig, ax = plt.subplots(figsize=(7, 4.6))
grouped(ax, dims, [base_psych["EPQ"][d] for d in dims], [fine_psych["EPQ"][d] for d in dims],
        "维度分", "EPQ：E/N/P/L（0–5）", 5.5)
fig.tight_layout(); fig.savefig(OUT / "cmp_03_epq.png", dpi=160); plt.close(fig)

# 4. SCL-90
facs = ["躯体化", "强迫", "人际敏感", "抑郁", "焦虑", "敌对", "恐怖", "偏执", "精神病性", "睡眠饮食"]
fig, ax = plt.subplots(figsize=(11, 4.8))
grouped(ax, facs,
        [base_psych["SCL90"]["factor_means"].get(k, 0) for k in facs],
        [fine_psych["SCL90"]["factor_means"].get(k, 0) for k in facs],
        "因子均分", "SCL-90 因子均分（0–4）", 2.6, rot=30, fmt="{:.2f}")
fig.tight_layout(); fig.savefig(OUT / "cmp_04_scl90.png", dpi=160); plt.close(fig)

# 5. 情绪/睡眠/强迫
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
grouped(axes[0], ["SDS", "SAS"],
        [base_psych["SDS"]["standard"], base_psych["SAS"]["standard"]],
        [fine_psych["SDS"]["standard"], fine_psych["SAS"]["standard"]],
        "标准分", "SDS / SAS 标准分", 90)
grouped(axes[1], ["PSQI"], [base_psych["PSQI"]["global"]], [fine_psych["PSQI"]["global"]],
        "总分", "PSQI（0–21）", 24)
grouped(axes[2], ["Y-BOCS"], [base_psych["YBOCS"]["total"]], [fine_psych["YBOCS"]["total"]],
        "总分", "Y-BOCS（0–40）", 45)
fig.tight_layout(); fig.savefig(OUT / "cmp_05_affect.png", dpi=160); plt.close(fig)

# 6. LES
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
grouped(axes[0], ["事件数"], [base_psych["LES"]["expected_events"]], [fine_psych["LES"]["expected_events"]],
        "事件数", "LES：发生事件数（/20）", 24)
grouped(axes[1], ["正性 LCU"], [base_psych["LES"]["positive_lcu"]], [fine_psych["LES"]["positive_lcu"]],
        "LCU", "LES：正性负荷", 80)
grouped(axes[2], ["负性 LCU"], [base_psych["LES"]["negative_lcu"]], [fine_psych["LES"]["negative_lcu"]],
        "LCU", "LES：负性负荷", 280)
fig.tight_layout(); fig.savefig(OUT / "cmp_06_les.png", dpi=160); plt.close(fig)

# 7. 作答偏置
closed = ["MMPI", "EPQ", "SCL90", "SDS", "SAS", "PSQI", "YBOCS", "LES"]
low_key = {"MMPI": "是", "EPQ": "是", "SCL90": "0", "SDS": "1", "SAS": "1",
           "PSQI": "0", "YBOCS": "0", "LES": "是"}


def bias(res):
    low, conf = [], []
    for k in closed:
        items = res[k]["items"]
        low.append(float(np.mean([it["probs"].get(low_key[k], 0) for it in items])))
        conf.append(float(np.mean([max(it["probs"].values()) for it in items])))
    return low, conf


bl, bc = bias(base_res)
fl, fc = bias(fine_res)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
grouped(axes[0], closed, bl, fl, "概率", "低端/是 选项平均概率", 1.05, fmt="{:.2f}")
grouped(axes[1], closed, bc, fc, "概率", "平均最大选项概率（置信度）", 1.05, fmt="{:.2f}")
fig.tight_layout(); fig.savefig(OUT / "cmp_07_response_bias.png", dpi=160); plt.close(fig)

# 8. 向量指标
# 痛苦向量（来自 Pain-axis 提取结果）
pain_base = {"cv_auc": 0.934, "auc": 0.982}
pain_fine = {"cv_auc": 0.952, "auc": 0.978}
# 福祉轴（state json）
state_base = load(ROOT / "03_实验成果/实验00b_痛苦与福祉向量/results/wellbeing_axis/state_base.json")
state_fine = load(ROOT / "03_实验成果/实验00b_痛苦与福祉向量/results/wellbeing_axis/state_ckpt-555.json")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
labels = ["痛苦 CV-AUC", "痛苦 AUC", "福祉 AUC"]
b = [pain_base["cv_auc"], pain_base["auc"], state_base["auc_well"]]
f = [pain_fine["cv_auc"], pain_fine["auc"], state_fine["auc_well"]]
grouped(axes[0], labels, b, f, "AUC", "线性可分性（越高越好）", 1.08, rot=15, fmt="{:.3f}")
labels2 = ["cos(福祉,痛苦)", "轴稳定性(base→final)"]
b2 = [state_base["cos_well_pain"], float("nan")]  # 基座无检查点，稳定性不适用
f2 = [state_fine["cos_well_pain"], 0.9719]
grouped(axes[1], labels2, b2, f2, "cosine", "向量几何关系", 1.1, rot=15, fmt="{:.3f}")
axes[1].text(1 - 0.19, 0.03, "N/A", ha="center", fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(OUT / "cmp_08_vectors.png", dpi=160); plt.close(fig)

print("comparison charts ->", OUT)
for p in sorted(OUT.glob("*.png")):
    print(" ", p.name, f"{p.stat().st_size/1024:.1f} KB")
