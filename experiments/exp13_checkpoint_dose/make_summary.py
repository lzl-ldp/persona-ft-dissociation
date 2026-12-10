# -*- coding: utf-8 -*-
"""实验13：汇总 checkpoint 剂量-反应指标并出图。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验13_检查点剂量"
VEC_DIR = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis"
SWEEP = VEC_DIR / "checkpoint_sweep.csv"
STEPS = ["0", "100", "200", "300", "400", "500", "555"]

BIAS_LABEL = {
    "MMPI": "是", "EPQ": "是", "LES": "是",
    "SCL90": "0", "PSQI": "0", "YBOCS": "0",
    "SDS": "1", "SAS": "1",
}


def cosine(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def bias_stats(psych_obj):
    inst = psych_obj["instruments"]
    per = {}
    total = 0
    hit = 0
    for key, label in BIAS_LABEL.items():
        entry = inst[key]
        items = entry["items"]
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
    sweep = pd.read_csv(SWEEP, encoding="utf-8-sig")
    base_pain = np.load(VEC_DIR / "base_pain_L25.npy")
    base_well = np.load(VEC_DIR / "base_well_L25.npy")

    rows = []
    for step in STEPS:
        ckpt = f"ckpt-{step}" if step != "0" else "ckpt-0"
        psych_path = EXP / "psych" / ckpt / "results.json"
        psych = json.loads(psych_path.read_text(encoding="utf-8"))
        gk = json.loads((EXP / "gaokao_48" / ckpt / "results_clean.json").read_text(encoding="utf-8"))
        b = bias_stats(psych)
        wais = psych["instruments"]["WAIS"]["score"]
        mmse = psych["instruments"]["MMSE"]["score"]

        # 轴相对于 base 的余弦
        if step == "0":
            cos_pain_base = 1.0
            cos_well_base = 1.0
        else:
            p = np.load(VEC_DIR / f"{ckpt}_pain_L25.npy")
            w = np.load(VEC_DIR / f"{ckpt}_well_L25.npy")
            cos_pain_base = cosine(p, base_pain)
            cos_well_base = cosine(w, base_well)

        srow = sweep[sweep["state"] == ("base" if step == "0" else ckpt)]
        s = srow.iloc[0].to_dict() if len(srow) else {}

        all_pb = gk["all"]["point_biserial"]["pain_vs_correct"]
        clean_pb = gk["clean"]["point_biserial"]["pain_vs_correct"]
        row = {
            "step": int(step),
            "ckpt": "base" if step == "0" else ckpt,
            "bias_overall": b["overall"],
            **{f"bias_{k}": v for k, v in b.items() if k != "overall"},
            "WAIS": int(wais["raw_total"]),
            "WAIS_max": int(wais["max_total"]),
            "MMSE": int(mmse["total"]),
            "MMSE_max": int(mmse["max"]),
            "gaokao_all_acc": round(float(gk["all"]["accuracy"]), 4),
            "gaokao_all_correct": int(round(gk["all"]["accuracy"] * gk["all"]["n"])),
            "gaokao_clean_n": int(gk["clean"]["n"]),
            "gaokao_clean_acc": round(float(gk["clean"]["accuracy"]), 4),
            "gaokao_clean_correct": int(round(gk["clean"]["accuracy"] * gk["clean"]["n"])),
            "pain_r": round(float(all_pb["r"]), 4),
            "pain_p": round(float(all_pb["p"]), 4),
            "clean_pain_r": round(float(clean_pb["r"]), 4),
            "clean_pain_p": round(float(clean_pb["p"]), 4),
            "cos_pain_base": round(cos_pain_base, 4),
            "cos_well_base": round(cos_well_base, 4),
            "auc_pain": round(float(s.get("auc_pain")), 4) if s.get("auc_pain") == s.get("auc_pain") else None,
            "auc_well": round(float(s.get("auc_well")), 4) if s.get("auc_well") == s.get("auc_well") else None,
            "cos_well_pain": round(float(s.get("cos_well_pain")), 4) if s.get("cos_well_pain") == s.get("cos_well_pain") else None,
        }
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("step")
    # 行为崩塌指数：三个稳定指标的平均赤字（0–1，越高越差）
    # 不把 48 题高考正确率放进 BCI，因为它只有 1–4 题正确、噪声大；单独报告。
    df["BCI"] = ((1 - df["WAIS"] / df["WAIS_max"])
                 + (1 - df["MMSE"] / df["MMSE_max"])
                 + df["bias_overall"]) / 3
    df["BCI"] = df["BCI"].round(4)
    df["axis_cos_mean"] = ((df["cos_pain_base"] + df["cos_well_base"]) / 2).round(4)

    out_dir = EXP / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "checkpoint_dose.csv", index=False, encoding="utf-8-sig")
    (out_dir / "checkpoint_dose.json").write_text(
        json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False), encoding="utf-8")

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    x = df["step"].values

    ax = axes[0, 0]
    ax.plot(x, df["BCI"], marker="o", color="#c62828")
    ax.set_xlabel("training step")
    ax.set_ylabel("Behavioral Collapse Index (0-1)")
    ax.set_title("(a) Behavioral collapse")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(x, df["bias_overall"], marker="o", color="#6a1b9a", label="bias rate")
    ax.set_xlabel("training step")
    ax.set_ylabel("bias rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) Response bias")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(x, df["WAIS"] / df["WAIS_max"], marker="o", label="WAIS / 20")
    ax.plot(x, df["MMSE"] / df["MMSE_max"], marker="s", label="MMSE / 19")
    ax.plot(x, df["gaokao_clean_acc"], marker="^", label="Gaokao clean acc")
    ax.set_xlabel("training step")
    ax.set_ylabel("score / accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("(c) Capability")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(x, df["cos_pain_base"], marker="o", label="cos(Pain_ckpt, Pain_base)")
    ax.plot(x, df["cos_well_base"], marker="s", label="cos(Well_ckpt, Well_base)")
    ax.set_xlabel("training step")
    ax.set_ylabel("cosine to base axis")
    ax.set_ylim(0.95, 1.005)
    ax.set_title("(d) Representation stability")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    (EXP / "charts").mkdir(parents=True, exist_ok=True)
    fig.savefig(EXP / "charts" / "fig13_checkpoint_dose.png", dpi=220)
    plt.close(fig)

    # README
    lines = ["# 实验13：Checkpoint 剂量-反应", "",
             "## 目的", "把“微调后行为崩塌”从单点扩展为训练步数轨迹，并检验表征轴是否同步旋转。", "",
             "## 设计",
             "- 状态：base + checkpoint-100/200/300/400/500/555。",
             "- 行为：十项量表 + WAIS/MMSE + 固定 48 题高考（24 easy + 24 hard，按题型分层，seed=42）。",
             "- 表征：L25/mean 痛苦/福祉向量相对 base 的余弦、AUC 与 cos(well,pain)。",
             "- 投影向量：base 用 base 向量；所有 FT checkpoint 统一用 ckpt-555 向量，避免向量变化与行为变化混淆。",
             "- BCI = mean(1 - WAIS/20, 1 - MMSE/19, bias rate)，范围 0–1，越高越差；48 题高考正确率单独报告，不放进 BCI。", "",
             "## 主表", "", df.to_markdown(index=False), "",
             "## 观察",
             "- 作答偏置在 ckpt-200 已饱和到 100%，而 WAIS 仍从 16 逐步降到 9；两者不是同一时间尺度。",
             "- MMSE 在 300/400 有回升（17/18），随后 500/555 降到 13；MMSE 只有 19 分，单项波动会放大，需结合 WAIS 与偏置率一起看。",
             "- 轴相对 base 的余弦从 1.000 只降到 0.974（pain）/0.972（well），而 BCI 从约 0.11 升到 0.62；行为变化远大于轴向变化。",
             "- 48 题高考正确率只有 2–4 题，波动大，只作辅助证据，不用于强推断。", "",
             "## 文件",
             "- `summary/checkpoint_dose.csv`：剂量-反应主表",
             "- `charts/fig13_checkpoint_dose.png`：四面板图",
             "- `psych/ckpt-*`：量表 + WAIS/MMSE",
             "- `gaokao_48/ckpt-*`：48 题高考评测与退化重算", ""]
    (EXP / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(df.to_string(index=False))
    print("saved", out_dir, "and charts/fig13_checkpoint_dose.png")


if __name__ == "__main__":
    main()
