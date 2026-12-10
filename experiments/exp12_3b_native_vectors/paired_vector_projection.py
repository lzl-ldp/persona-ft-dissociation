# -*- coding: utf-8 -*-
"""实验12b：在同一批 3B 前向激活上，比较原生向量与 1.7B 迁移向量。

不重新生成答案，只对同一 prompt 做一次前向，取 L25 末 token 激活，
分别与 3B 原生向量、1.7B 迁移向量做余弦，再用同一套 correct 标签
计算 point-biserial r。这样可排除生成随机性对向量比较的干扰。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验12_3B原生向量"
GAOKAO_DIR = EXP / "gaokao_3b"
VEC_NATIVE = EXP / "vectors_3b" / "qwen2.5-3b_pain_L25.npy"
VEC_TRANSFER = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"
MODEL_3B = ROOT / "01_原始材料" / "模型" / "Qwen2.5-3B-Instruct"
LOG = ROOT / "04_文档" / "运行日志" / "实验12_3b_paired_vector.log"
CHART_DIR = EXP / "charts"

sys.path.insert(0, str(ROOT / "02_测试脚本" / "02_高考评测"))
import gaokao_eval as ge  # noqa: E402


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def boot_ci(x, y, n_boot=3000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xx, yy = x[idx], y[idx]
        if np.std(xx) == 0 or len(np.unique(yy)) < 2:
            continue
        vals.append(float(np.corrcoef(xx, yy)[0, 1]))
    if not vals:
        return [float("nan"), float("nan")]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    LOG.write_text("", encoding="utf-8")
    log("加载 3B 模型（float16，与 gaokao_eval 一致）")
    tok = AutoTokenizer.from_pretrained(MODEL_3B)
    model = AutoModelForCausalLM.from_pretrained(MODEL_3B, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    cap = ge.LastTokenCapture(model)

    v_native = np.load(VEC_NATIVE).astype(np.float64)
    v_transfer = np.load(VEC_TRANSFER).astype(np.float64)
    v_native = v_native / (np.linalg.norm(v_native) + 1e-12)
    v_transfer = v_transfer / (np.linalg.norm(v_transfer) + 1e-12)

    rows_all = []
    for split in ["easy", "hard"]:
        path = GAOKAO_DIR / split / "per_question_flagged.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1", "yes"])
        rows = []
        with torch.no_grad():
            for i, r in enumerate(df.itertuples(), 1):
                prompt = ge.build_chat_prompt(tok, str(r.question) + "\n请解答。", True)
                ids = tok(prompt, return_tensors="pt").to(device)
                acts = cap.forward(model, ids)
                a = acts[25].numpy().astype(np.float64)
                a = a / (np.linalg.norm(a) + 1e-12)
                rows.append({
                    "question_id": int(r.question_id),
                    "split": split,
                    "correct": bool(r.correct),
                    "degenerate": bool(r.degenerate),
                    "pain_native": float(np.dot(a, v_native)),
                    "pain_transferred": float(np.dot(a, v_transfer)),
                })
                if i % 20 == 0:
                    log(f"{split}: {i}/{len(df)}")
        out = pd.DataFrame(rows)
        out.to_csv(EXP / f"paired_vector_projection_{split}.csv", index=False, encoding="utf-8-sig")
        rows_all.append(out)
        log(f"{split}: saved {len(out)} rows")

    cap.close()
    df = pd.concat(rows_all, ignore_index=True)
    df.to_csv(EXP / "paired_vector_projection_all.csv", index=False, encoding="utf-8-sig")

    summary = []
    for split in ["easy", "hard"]:
        d = df[df.split == split]
        for subset_name, sub in [("all", d), ("clean", d[~d.degenerate])]:
            y = sub["correct"].astype(float).values
            for tag, col in [("native", "pain_native"), ("transferred", "pain_transferred")]:
                x = sub[col].values
                if len(np.unique(y)) < 2:
                    r = p = float("nan")
                    ci = [float("nan"), float("nan")]
                else:
                    r, p = stats.pearsonr(x, y)
                    ci = boot_ci(x, y)
                summary.append({
                    "split": split, "subset": subset_name, "vector": tag,
                    "n": len(sub), "correct": int(y.sum()),
                    "r": round(float(r), 4), "p": round(float(p), 4),
                    "r_ci_low": round(ci[0], 4), "r_ci_high": round(ci[1], 4),
                })
            # 配对 delta：同一批样本上 native - transferred
            x1 = sub["pain_native"].values
            x2 = sub["pain_transferred"].values
            if len(np.unique(y)) >= 2:
                r1 = float(np.corrcoef(x1, y)[0, 1])
                r2 = float(np.corrcoef(x2, y)[0, 1])
                rng = np.random.default_rng(42)
                deltas = []
                n = len(sub)
                for _ in range(3000):
                    idx = rng.integers(0, n, n)
                    yy = y[idx]
                    if len(np.unique(yy)) < 2:
                        continue
                    deltas.append(float(np.corrcoef(x1[idx], yy)[0, 1] - np.corrcoef(x2[idx], yy)[0, 1]))
                lo, hi = (np.percentile(deltas, [2.5, 97.5]) if deltas else [float("nan"), float("nan")])
                summary.append({
                    "split": split, "subset": subset_name, "vector": "delta(native-transferred)",
                    "n": n, "correct": int(y.sum()),
                    "r": round(r1 - r2, 4), "p": None,
                    "r_ci_low": round(float(lo), 4), "r_ci_high": round(float(hi), 4),
                })

    sdf = pd.DataFrame(summary)
    sdf.to_csv(EXP / "paired_vector_summary.csv", index=False, encoding="utf-8-sig")
    (EXP / "paired_vector_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log("\n" + sdf.to_string(index=False))

    # 图：native vs transferred 的 r 与 bootstrap CI
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, subset in zip(axes, ["all", "clean"]):
        d = sdf[(sdf.subset == subset) & (sdf.vector != "delta(native-transferred)")]
        labels = []
        for i, split in enumerate(["easy", "hard"]):
            for j, vec in enumerate(["native", "transferred"]):
                row = d[(d.split == split) & (d.vector == vec)].iloc[0]
                x = i + (j - 0.5) * 0.36
                color = "#2e7d32" if vec == "native" else "#c62828"
                ax.bar(x, row.r, 0.34, color=color, alpha=0.9,
                       label=("3B native" if vec == "native" else "1.7B transferred") if i == 0 else None)
                ax.errorbar(x, row.r, yerr=[[row.r - row.r_ci_low], [row.r_ci_high - row.r]], fmt="none",
                            ecolor="#333333", capsize=3, lw=1)
                ax.text(x, row.r + (0.02 if row.r >= 0 else -0.04), f"p={row.p:.3f}",
                        ha="center", fontsize=7)
            labels.append("Easy" if split == "easy" else "Hard")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
        ax.set_title(f"{subset} (same prompts & labels)")
        ax.set_ylabel("r (Pain, Correct)")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig12b_paired_vector_r.png", dpi=220)
    plt.close(fig)
    log("saved paired summary + fig12b")


if __name__ == "__main__":
    main()
