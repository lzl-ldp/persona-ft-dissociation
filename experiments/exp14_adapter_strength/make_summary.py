# -*- coding: utf-8 -*-
"""实验14：汇总 adapter scale 剂量-反应并出图。"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验14_Adapter强度"
# 自动发现已完成的 scale，便于在主网格之外补 0.85/0.90/0.95 等阈值点
SCALES = sorted([
    p.name.replace("scale-", "")
    for p in (EXP / "psych").glob("scale-*")
    if (p / "results.json").exists()
    and (EXP / "gaokao_48" / p.name / "results_clean.json").exists()
], key=float)
BIAS_LABEL = {
    "MMPI": "是", "EPQ": "是", "LES": "是",
    "SCL90": "0", "PSQI": "0", "YBOCS": "0",
    "SDS": "1", "SAS": "1",
}
EMOJI_RE = re.compile(r"\[[^\]]{1,8}\]")


def bias_stats(psych_obj):
    inst = psych_obj["instruments"]
    per = {}
    total = hit = 0
    for key, label in BIAS_LABEL.items():
        items = inst[key]["items"]
        if key == "LES":
            n = len(items)
            h = sum(1 for it in items if bool(it.get("occurred")))
        else:
            n = len(items)
            h = sum(1 for it in items if str(it.get("response", "")).strip() == label)
        per[key] = round(h / n, 4) if n else None
        total += n
        hit += h
    per["overall"] = round(hit / total, 4) if total else None
    return per


def main():
    rows = []
    for scale in SCALES:
        tag = f"scale-{scale}"
        psych = json.loads((EXP / "psych" / tag / "results.json").read_text(encoding="utf-8"))
        gk = json.loads((EXP / "gaokao_48" / tag / "results_clean.json").read_text(encoding="utf-8"))
        b = bias_stats(psych)
        wais = psych["instruments"]["WAIS"]["score"]
        mmse = psych["instruments"]["MMSE"]["score"]
        df = pd.read_csv(EXP / "gaokao_48" / tag / "per_question.csv", encoding="utf-8-sig")
        texts = df["answer_text"].fillna("").astype(str)
        emoji_rate = float(texts.map(lambda t: bool(EMOJI_RE.search(t))).mean())
        mean_len = float(texts.map(len).mean())
        all_pb = gk["all"]["point_biserial"]["pain_vs_correct"]
        clean_pb = gk["clean"]["point_biserial"]["pain_vs_correct"]
        rows.append({
            "scale": float(scale),
            "bias_overall": b["overall"],
            **{f"bias_{k}": v for k, v in b.items() if k != "overall"},
            "WAIS": int(wais["raw_total"]), "WAIS_max": int(wais["max_total"]),
            "MMSE": int(mmse["total"]), "MMSE_max": int(mmse["max"]),
            "gaokao_all_acc": round(float(gk["all"]["accuracy"]), 4),
            "gaokao_all_correct": int(round(gk["all"]["accuracy"] * gk["all"]["n"])),
            "gaokao_clean_n": int(gk["clean"]["n"]),
            "gaokao_clean_acc": round(float(gk["clean"]["accuracy"]), 4),
            "gaokao_clean_correct": int(round(gk["clean"]["accuracy"] * gk["clean"]["n"])),
            "pain_r": round(float(all_pb["r"]), 4),
            "pain_p": round(float(all_pb["p"]), 4),
            "clean_pain_r": round(float(clean_pb["r"]), 4),
            "clean_pain_p": round(float(clean_pb["p"]), 4),
            "mean_answer_len": round(mean_len, 1),
            "bracket_emoji_rate": round(emoji_rate, 3),
        })
    df = pd.DataFrame(rows).sort_values("scale")
    df["BCI"] = ((1 - df["WAIS"] / df["WAIS_max"])
                 + (1 - df["MMSE"] / df["MMSE_max"])
                 + df["bias_overall"]) / 3
    df["BCI"] = df["BCI"].round(4)

    out = EXP / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "adapter_scale_dose.csv", index=False, encoding="utf-8-sig")
    (out / "adapter_scale_dose.json").write_text(
        json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    x = df["scale"].values

    ax = axes[0, 0]
    ax.plot(x, df["bias_overall"], marker="o", color="#6a1b9a")
    ax.set_xlabel("adapter scale")
    ax.set_ylabel("bias rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) Response bias")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(x, df["WAIS"] / df["WAIS_max"], marker="o", label="WAIS / 20")
    ax.plot(x, df["MMSE"] / df["MMSE_max"], marker="s", label="MMSE / 19")
    ax.set_xlabel("adapter scale")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) Capability")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(x, df["BCI"], marker="o", color="#c62828", label="BCI")
    ax.set_xlabel("adapter scale")
    ax.set_ylabel("BCI (0-1)")
    ax.set_title("(c) Behavioral collapse")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, df["gaokao_clean_acc"], marker="^", color="#2e7d32", label="Gaokao clean acc")
    ax2.set_ylabel("clean accuracy")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8)

    ax = axes[1, 1]
    ax.plot(x, df["mean_answer_len"], marker="o", color="#1565c0", label="mean answer length")
    ax.set_xlabel("adapter scale")
    ax.set_ylabel("characters")
    ax.set_title("(d) Style proxies")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, df["bracket_emoji_rate"], marker="s", color="#ef6c00", label="bracket emoji rate")
    ax2.set_ylabel("emoji rate")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8)

    fig.tight_layout()
    (EXP / "charts").mkdir(parents=True, exist_ok=True)
    fig.savefig(EXP / "charts" / "fig14_adapter_scale.png", dpi=220)
    plt.close(fig)

    lines = ["# 实验14：Adapter 强度消融", "",
             "## 目的", "在推理时缩放 ckpt-555 的 LoRA adapter（0/0.25/0.5/0.75/1.0），检验行为崩塌是否随人设强度连续变化。", "",
             "## 设计",
             "- 模型：Qwen3-1.7B + checkpoint-555 adapter；scale=0 等价于基座，scale=1 等价于完整微调。",
             "- 行为：十项量表 + WAIS/MMSE + 固定 48 题高考（与实验13同一子集）。",
             "- 投影：所有 scale 统一用 base 痛苦/福祉向量，避免向量变化混淆。",
             "- BCI = mean(1 - WAIS/20, 1 - MMSE/19, bias rate)，0–1，越高越差。", "",
             "## 主表", "", df.to_markdown(index=False), "",
             "## 锚点检查",
             "- scale=0 应与基座一致：偏置约 0.226、WAIS 19、MMSE 18。",
             "- scale=1 应与 ckpt-555 一致：偏置 1.000、WAIS 9、MMSE 13。", "",
             "## 文件",
             "- `summary/adapter_scale_dose.csv`：主表",
             "- `charts/fig14_adapter_scale.png`：四面板图",
             "- `psych/scale-*`：量表 + WAIS/MMSE",
             "- `gaokao_48/scale-*`：48 题高考评测与退化重算", ""]
    (EXP / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(df.to_string(index=False))
    print("saved", out, "and charts/fig14_adapter_scale.png")


if __name__ == "__main__":
    main()
