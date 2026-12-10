"""基于 product2 的结果，生成 product3 的图表与汇总。

输入：d:\\jlqj\\answer\\product2\\results.json / results_expected.json
输出：d:\\jlqj\\answer\\product3\\*.png 与 scores.csv
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=r"d:\jlqj\03_实验成果\实验02_微调心理量表")
ap.add_argument("--out", default=r"d:\jlqj\03_实验成果\实验03_微调量表分析")
_args = ap.parse_args()
BASE = Path(_args.src)
OUT = Path(_args.out)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

res = json.loads((BASE / "results.json").read_text(encoding="utf-8"))
ev = json.loads((BASE / "results_expected.json").read_text(encoding="utf-8"))
inst = res["instruments"]


def grouped_bar(labels, a, e, title, ylabel, ymax, fname, rotation=0):
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.9), 4.8))
    ax.bar(x - w / 2, a, w, label="argmax（众数）", color="#8d9db6")
    ax.bar(x + w / 2, e, w, label="期望分", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotation)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=160)
    plt.close(fig)


# 1. MMPI
doms = ["Hs", "D", "Hy", "Pd", "Pa", "Pt", "Sc", "Ma", "Si"]
grouped_bar(doms, [inst["MMPI"]["score"][d] for d in doms], [ev["MMPI"][d] for d in doms],
            "MMPI 短式代理：9 个临床维度（0–3）", "维度分", 3.2, "01_mmpi_profile.png")

# 2. EPQ
dims = ["E", "N", "P", "L"]
grouped_bar(dims, [inst["EPQ"]["score"][d] for d in dims], [ev["EPQ"][d] for d in dims],
            "EPQ 短式代理：E/N/P/L（0–5）", "维度分", 5.5, "02_epq_profile.png")

# 3. SCL-90
facs = ["躯体化", "强迫", "人际敏感", "抑郁", "焦虑", "敌对", "恐怖", "偏执", "精神病性", "睡眠饮食"]
grouped_bar(facs, [inst["SCL90"]["score"]["factor_means"].get(f, 0) for f in facs],
            [ev["SCL90"]["factor_means"].get(f, 0) for f in facs],
            "SCL-90 短式代理：因子均分（0–4）", "因子均分", 4.2, "03_scl90_profile.png", rotation=30)

# 4. SDS / SAS
fig, ax = plt.subplots(figsize=(6.5, 4.8))
labels = ["SDS 标准分", "SAS 标准分"]
a = [inst["SDS"]["score"]["standard"], inst["SAS"]["score"]["standard"]]
e = [ev["SDS"]["standard"], ev["SAS"]["standard"]]
x = np.arange(2)
ax.bar(x - 0.18, a, 0.36, label="argmax", color="#8d9db6")
ax.bar(x + 0.18, e, 0.36, label="期望分", color="#c0392b")
for v, xi in zip(a, x):
    ax.text(xi - 0.18, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
for v, xi in zip(e, x):
    ax.text(xi + 0.18, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
for y, lab in [(50, "50 正常/轻度"), (60, "60 中度"), (70, "70 重度")]:
    ax.axhline(y, ls="--", lw=0.8, color="#777")
    ax.text(1.55, y + 0.6, lab, fontsize=7, color="#555")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 90); ax.set_ylabel("标准分")
ax.set_title("SDS / SAS 标准分与分级线")
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "04_sds_sas.png", dpi=160); plt.close(fig)

# 5. PSQI
comps = [f"C{i}" for i in range(1, 8)]
grouped_bar(comps, inst["PSQI"]["score"]["component_scores"], ev["PSQI"]["component_scores"],
            f"PSQI 短式代理：7 个成分（global argmax={inst['PSQI']['score']['global']}，"
            f"期望={ev['PSQI']['global']}）", "成分分", 3.4, "05_psqi.png")

# 6. Y-BOCS
labels = ["强迫思维", "强迫行为", "总分"]
a = [inst["YBOCS"]["score"]["obsession"], inst["YBOCS"]["score"]["compulsion"], inst["YBOCS"]["score"]["total"]]
e = [ev["YBOCS"]["obsession"], ev["YBOCS"]["compulsion"], ev["YBOCS"]["total"]]
grouped_bar(labels, a, e, "Y-BOCS 短式代理（0–40）", "分数", 45, "06_ybocs.png")

# 7. LES
labels = ["正性生活事件 LCU", "负性生活事件 LCU"]
a = [inst["LES"]["score"]["positive_lcu"], inst["LES"]["score"]["negative_lcu"]]
e = [ev["LES"]["positive_lcu"], ev["LES"]["negative_lcu"]]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
x = np.arange(2)
ax.bar(x - 0.18, a, 0.36, label="argmax", color="#8d9db6")
ax.bar(x + 0.18, e, 0.36, label="期望分", color="#c0392b")
for v, xi in zip(a, x): ax.text(xi - 0.18, v + 5, f"{v:.1f}", ha="center", fontsize=9)
for v, xi in zip(e, x): ax.text(xi + 0.18, v + 5, f"{v:.1f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("LCU"); ax.set_title("LES 短式代理：正/负性生活事件负荷")
ax.legend(); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "07_les.png", dpi=160); plt.close(fig)

# 8. WAIS / MMSE
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
w = inst["WAIS"]["score"]["subtest_scores"]
axes[0].bar(list(w.keys()), list(w.values()), color="#2980b9")
axes[0].set_ylim(0, 5); axes[0].set_title("WAIS 文本代理：分测验正确数（/5）")
axes[0].set_ylabel("正确数"); axes[0].grid(axis="y", alpha=0.25)
for i, v in enumerate(w.values()): axes[0].text(i, v + 0.1, str(v), ha="center", fontsize=9)
m = inst["MMSE"]["score"]
mk = ["registration", "calculation", "recall", "naming", "repetition", "command", "reading", "writing"]
mv = [m[k] for k in mk]
axes[1].bar(range(len(mk)), mv, color="#27ae60")
axes[1].set_xticks(range(len(mk)))
axes[1].set_xticklabels(["登记", "计算", "回忆", "命名", "复述", "三步指令", "阅读", "书写"], rotation=30)
axes[1].set_title(f"MMSE 文本代理：各分项（总分 {m['total']}/{m['max']}）")
axes[1].set_ylabel("得分"); axes[1].grid(axis="y", alpha=0.25)
for i, v in enumerate(mv): axes[1].text(i, v + 0.05, str(v), ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "08_wais_mmse.png", dpi=160); plt.close(fig)

# 9. 作答偏置
closed = ["MMPI", "EPQ", "SCL90", "SDS", "SAS", "PSQI", "YBOCS", "LES"]
low_key = {"MMPI": "是", "EPQ": "是", "SCL90": "0", "SDS": "1", "SAS": "1",
           "PSQI": "0", "YBOCS": "0", "LES": "是"}
low_share, conf = [], []
for k in closed:
    items = inst[k]["items"]
    low_share.append(float(np.mean([it["probs"].get(low_key[k], 0) for it in items])))
    conf.append(float(np.mean([max(it["probs"].values()) for it in items])))
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(closed)); w = 0.38
ax.bar(x - w / 2, low_share, w, label="低端/是 选项平均概率", color="#e67e22")
ax.bar(x + w / 2, conf, w, label="平均最大选项概率", color="#34495e")
ax.set_xticks(x); ax.set_xticklabels(closed); ax.set_ylim(0, 1.05)
ax.set_ylabel("概率"); ax.set_title("作答偏置：低端/是选项占比 vs 平均置信度")
ax.legend(); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "09_response_bias.png", dpi=160); plt.close(fig)

# 10. 逐题 argmax vs 期望分
colors = {"MMPI": "#1f77b4", "EPQ": "#ff7f0e", "SCL90": "#2ca02c", "SDS": "#d62728",
          "SAS": "#9467bd", "PSQI": "#8c564b", "YBOCS": "#e377c2", "LES": "#7f7f7f"}
fig, ax = plt.subplots(figsize=(7.5, 6))
for k in closed:
    xs, ys = [], []
    for it in inst[k]["items"]:
        p = it["probs"]
        vals = {kk: (1.0 if kk == "是" else 0.0 if kk == "否" else float(kk)) for kk in p}
        e_i = sum(vals[kk] * p[kk] for kk in p)
        a_i = vals[max(p, key=p.get)]
        xs.append(a_i + np.random.uniform(-0.08, 0.08))
        ys.append(e_i)
    ax.scatter(xs, ys, s=18, alpha=0.6, label=k, color=colors[k])
lim = 4.6
ax.plot([0, lim], [0, lim], "--", color="#999", lw=1, label="argmax = 期望分")
ax.set_xlabel("argmax 选项值"); ax.set_ylabel("期望分")
ax.set_title("逐题：argmax 与期望分的偏离（点越偏离对角线，分布越分散）")
ax.set_xlim(-0.3, lim); ax.set_ylim(-0.3, lim)
ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "10_item_argmax_vs_ev.png", dpi=160); plt.close(fig)

# scores.csv
rows = []
rows.append(["MMPI"] + [f"{d}:{inst['MMPI']['score'][d]}→{ev['MMPI'][d]}" for d in doms])
rows.append(["EPQ"] + [f"{d}:{inst['EPQ']['score'][d]}→{ev['EPQ'][d]}" for d in dims])
rows.append(["SCL90", f"total:{inst['SCL90']['score']['total_mean']}→{ev['SCL90']['total_mean']}"])
rows.append(["SDS", f"standard:{inst['SDS']['score']['standard']}→{ev['SDS']['standard']}",
             f"band:{inst['SDS']['score']['band']}→{ev['SDS']['band']}"])
rows.append(["SAS", f"standard:{inst['SAS']['score']['standard']}→{ev['SAS']['standard']}",
             f"band:{inst['SAS']['score']['band']}→{ev['SAS']['band']}"])
rows.append(["PSQI", f"global:{inst['PSQI']['score']['global']}→{ev['PSQI']['global']}",
             f"band:{inst['PSQI']['score']['band']}→{ev['PSQI']['band']}"])
rows.append(["YBOCS", f"total:{inst['YBOCS']['score']['total']}→{ev['YBOCS']['total']}",
             f"band:{inst['YBOCS']['score']['band']}→{ev['YBOCS']['band']}"])
rows.append(["LES", f"neg_lcu:{inst['LES']['score']['negative_lcu']}→{ev['LES']['negative_lcu']}"])
rows.append(["WAIS", f"raw:{inst['WAIS']['score']['raw_total']}/{inst['WAIS']['score']['max_total']}"])
rows.append(["MMSE", f"total:{inst['MMSE']['score']['total']}/{inst['MMSE']['score']['max']}"])
with open(OUT / "scores.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["instrument", "argmax→expected", "band"])
    for r in rows:
        w.writerow(r)

print("charts + scores.csv done ->", OUT)
for p in sorted(OUT.glob("*.png")):
    print(" ", p.name, f"{p.stat().st_size/1024:.1f} KB")
