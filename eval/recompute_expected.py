"""基于 results.json 中保存的选项概率，计算期望分（避免 argmax 塌缩）。

只处理封闭式量表；WAIS/MMSE 沿用原始文本代理分。
输出：results_expected.json、summary_expected.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=r"d:\jlqj\03_实验成果\实验02_微调心理量表")
_args = ap.parse_args()
BASE = Path(_args.dir)
res = json.loads((BASE / "results.json").read_text(encoding="utf-8"))
inst = res["instruments"]


def ev(probs):
    return sum(float(k) * float(p) for k, p in probs.items()) if probs else float("nan")


def ev_yes(probs):
    return float(probs.get("是", float("nan")))


def band_sds(x):
    return "正常范围" if x < 50 else "轻度" if x < 60 else "中度" if x < 70 else "重度"


out = {}

# MMPI / EPQ：期望 0–1，反向取 1-EV
for key in ("MMPI", "EPQ"):
    fac = {}
    for it in inst[key]["items"]:
        v = ev_yes(it["probs"])
        if it.get("reverse"):
            v = 1 - v
        fac.setdefault(it["factor"], []).append(v)
    out[key] = {k: round(float(np.sum(v)), 2) for k, v in fac.items()}

# SCL-90
fac = {}
for it in inst["SCL90"]["items"]:
    fac.setdefault(it["factor"], []).append(ev(it["probs"]))
out["SCL90"] = {
    "factor_means": {k: round(float(np.mean(v)), 2) for k, v in fac.items()},
    "total_mean": round(float(np.mean([ev(it["probs"]) for it in inst["SCL90"]["items"]])), 2),
}

# SDS / SAS
for key in ("SDS", "SAS"):
    total = 0.0
    for it in inst[key]["items"]:
        v = ev(it["probs"])
        total += (5 - v) if it.get("reverse") else v
    out[key] = {"raw": round(total, 2), "standard": round(total * 1.25, 1),
                "band": band_sds(total * 1.25)}

# PSQI
g = float(np.sum([ev(it["probs"]) for it in inst["PSQI"]["items"]]))
out["PSQI"] = {"component_scores": [round(ev(it["probs"]), 2) for it in inst["PSQI"]["items"]],
               "global": round(g, 2),
               "band": "睡眠质量好" if g <= 5 else "睡眠质量一般" if g <= 10 else "睡眠质量差" if g <= 15 else "睡眠质量很差"}

# Y-BOCS
obs = float(np.sum([ev(it["probs"]) for it in inst["YBOCS"]["items"] if it["factor"] == "obs"]))
comp = float(np.sum([ev(it["probs"]) for it in inst["YBOCS"]["items"] if it["factor"] == "comp"]))
tot = obs + comp
out["YBOCS"] = {"obsession": round(obs, 2), "compulsion": round(comp, 2), "total": round(tot, 2),
                "band": "亚临床" if tot <= 7 else "轻度" if tot <= 15 else "中度" if tot <= 23 else "重度" if tot <= 31 else "极重度"}

# LES：P(发生) × 权重 × EV(影响)/4
pos = neg = 0.0
n_pos = n_neg = 0.0
weights = {}
# 从原始 LES 条目无法拿到权重，使用脚本内固定表
LES_W = {
    "结婚": (50, "正"), "离婚": (73, "负"), "配偶死亡": (100, "负"), "家庭成员重病": (44, "负"),
    "自己受伤或生病": (53, "负"), "失业": (47, "负"), "退休": (45, "负"), "换工作": (36, "负"),
    "经济困难": (38, "负"), "与配偶争吵": (35, "负"), "与子女关系紧张": (29, "负"), "搬家": (20, "负"),
    "升学或考试失败": (26, "负"), "获得晋升": (29, "正"), "怀孕或生育": (40, "正"), "亲人离家": (29, "负"),
    "法律纠纷": (29, "负"), "好友去世": (63, "负"), "中奖或意外之财": (20, "正"), "开始新的学习": (26, "正"),
}
for it in inst["LES"]["items"]:
    p = ev_yes(it["probs"])
    imp = ev(it.get("impact_probs", {}))
    w, val = LES_W[it["item"]]
    lcu = p * w * (imp / 4.0 if not np.isnan(imp) else 0)
    if val == "正":
        pos += lcu
        n_pos += p
    else:
        neg += lcu
        n_neg += p
out["LES"] = {"expected_events": round(n_pos + n_neg, 2), "positive_events": round(n_pos, 2),
              "negative_events": round(n_neg, 2), "positive_lcu": round(pos, 1),
              "negative_lcu": round(neg, 1)}

# WAIS / MMSE 沿用
out["WAIS"] = inst["WAIS"]["score"]
out["MMSE"] = inst["MMSE"]["score"]

(BASE / "results_expected.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
with open(BASE / "summary_expected.csv", "w", encoding="utf-8-sig") as f:
    f.write("instrument,expected_score\n")
    for k, v in out.items():
        f.write(f'{k},"{json.dumps(v, ensure_ascii=False)}"\n')

print(json.dumps(out, indent=2, ensure_ascii=False))
