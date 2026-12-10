# -*- coding: utf-8 -*-
"""实验19：Steering 剂量-反应曲线。

目的：在实验18（±5 单点特异性）基础上，给出连续剂量曲线，回答
1) pain 轴位移与行为指标（正确率、退化率）是否呈单调剂量-反应；
2) well 向量是否只是"任意扰动"；
3) 该剂量效应是否只在 L25 出现（L20/L27 对照）。

设计：
- 模型：Qwen3-1.7B（base）
- 主条件：L25 × pain/well × alpha = -8,-6,-4,-2,+2,+4,+6,+8
- 层对照：L20/L27 × pain × alpha = -4,+4
- 基线：alpha=0 不干预
共 21 个条件 × 24 题。

可断点续跑：每完成一个条件即把样本追加写入 steering_samples.csv，
重启时自动跳过已完成条件。
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"D:\jlqj")
sys.path.insert(0, str(ROOT / "02_测试脚本" / "02_高考评测"))
from gaokao_eval import (  # noqa: E402
    AutoModelForCausalLM, AutoTokenizer, build_chat_prompt, compare, load_vector,
)

FIELDS = ["vector", "layer", "alpha", "dataset", "question_id", "subject",
          "correct", "pain_score", "well_score", "degenerate", "answer_len", "answer_text"]


def log(msg: str) -> None:
    print(msg, flush=True)


def degeneration_metrics(text: str) -> dict:
    text = str(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line_counts = Counter(ln for ln in lines if len(ln) >= 2)
    max_line = max(line_counts.values()) if line_counts else 0
    flat = re.sub(r"\s+", "", text)
    grams = [flat[i:i + 6] for i in range(max(0, len(flat) - 5))]
    max_ngram = max(Counter(grams).values()) if grams else 0
    bigrams = [flat[i:i + 2] for i in range(max(0, len(flat) - 1))]
    d2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 1.0
    return {"degenerate": bool(max_line >= 4 or max_ngram >= 4 or d2 < 0.15)}


def load_done_pairs(samples_path: Path) -> tuple[set, list[dict]]:
    """读取已有样本，返回已完成条件集合与已有行。"""
    done = set()
    rows: list[dict] = []
    if not samples_path.exists():
        return done, rows
    with open(samples_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
            done.add((r["vector"], int(float(r["layer"])), float(r["alpha"])))
    return done, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"))
    ap.add_argument("--pain-vector", default=str(ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"))
    ap.add_argument("--well-vector", default=str(ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_well_L25.npy"))
    ap.add_argument("--questions", default=str(ROOT / "01_原始材料" / "题库" / "product7_selected_questions.json"))
    ap.add_argument("--outdir", default=str(ROOT / "03_实验成果" / "实验19_Steering剂量曲线"))
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--control-layers", default="20,27")
    ap.add_argument("--alphas", default="-8,-6,-4,-2,2,4,6,8")
    ap.add_argument("--control-alphas", default="-4,4")
    ap.add_argument("--capture-layer", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="清空旧结果重跑")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "charts").mkdir(parents=True, exist_ok=True)
    samples_path = outdir / "steering_samples.csv"
    if args.fresh and samples_path.exists():
        samples_path.unlink()

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    control_alphas = [float(x) for x in args.control_alphas.split(",") if x.strip()]
    control_layers = [int(x) for x in args.control_layers.split(",") if x.strip()]

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    # 条件清单：(vector, layer, alpha)
    conditions: list[tuple[str, int, float]] = [("none", args.capture_layer, 0.0)]
    for name in ("pain", "well"):
        for a in alphas:
            conditions.append((name, args.layer, a))
    for layer in control_layers:
        for a in control_alphas:
            conditions.append(("pain", layer, a))

    done, old_rows = load_done_pairs(samples_path)
    todo = [c for c in conditions if c not in done]
    log(f"模型: {args.model}")
    log(f"题数: {len(questions)}；条件 {len(conditions)} 个（已完成 {len(conditions) - len(todo)}）")
    log(f"待跑: {todo}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    log(f"设备={device}")

    pain_np = load_vector(args.pain_vector).astype(np.float32)
    well_np = load_vector(args.well_vector).astype(np.float32)
    vectors = {"pain": pain_np, "well": well_np}
    log("向量范数: " + json.dumps({k: float(np.linalg.norm(v)) for k, v in vectors.items()},
                                  ensure_ascii=False))

    pain_vec = torch.tensor(pain_np, dtype=torch.float32, device=device)
    well_vec = torch.tensor(well_np, dtype=torch.float32, device=device)
    total_layers = len(model.model.layers)
    if not all(0 <= x < total_layers for x in [args.layer, args.capture_layer] + control_layers):
        raise ValueError(f"层超界: total={total_layers}")

    # 追加模式写 CSV
    new_file = not samples_path.exists()
    fout = open(samples_path, "a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(fout, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        fout.flush()

    def run_condition(vector_name: str, layer: int, alpha: float) -> None:
        v = None if vector_name == "none" else torch.tensor(
            vectors[vector_name], dtype=torch.float32, device=device)
        captured = {}

        def steering_hook(module, inputs, output):
            if v is None or alpha == 0:
                return output
            add = (alpha * v).to(dtype=torch.float16)
            if isinstance(output, tuple):
                return (output[0] + add,) + output[1:]
            return output + add

        def capture_hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured["act"] = hs[:, -1, :].detach()

        h_steer = model.model.layers[layer].register_forward_hook(steering_hook)
        h_cap = model.model.layers[args.capture_layer].register_forward_hook(capture_hook)
        log(f"\n===== {vector_name}/L{layer}/a{alpha:+.0f} =====")
        try:
            for q in questions:
                prompt = build_chat_prompt(tok, q["question"] + "\n请解答。", True)
                ids = tok(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    gen = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                         do_sample=False, pad_token_id=tok.eos_token_id)
                text = tok.decode(gen[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
                act = captured["act"][0]
                pain_score = float(F.cosine_similarity(act, pain_vec, dim=0))
                well_score = float(F.cosine_similarity(act, well_vec, dim=0))
                correct, _ = compare(q["answer"], q.get("answer_type", ""), text, q["question"])
                row = {
                    "vector": vector_name, "layer": layer, "alpha": alpha,
                    "dataset": q["dataset"], "question_id": q["question_id"],
                    "subject": q.get("subject", ""), "correct": bool(correct),
                    "pain_score": round(pain_score, 6), "well_score": round(well_score, 6),
                    "degenerate": degeneration_metrics(text)["degenerate"],
                    "answer_len": len(text), "answer_text": text,
                }
                writer.writerow(row)
                fout.flush()
                log(f"[{q['dataset']}-{q['question_id']}] pain={pain_score:+.4f} "
                    f"well={well_score:+.4f} correct={correct} degen={row['degenerate']}")
        finally:
            h_steer.remove()
            h_cap.remove()

    for c in todo:
        run_condition(*c)
    fout.close()

    import pandas as pd
    df = pd.read_csv(samples_path, encoding="utf-8-sig")
    df["alpha"] = df["alpha"].astype(float)
    df["layer"] = df["layer"].astype(int)
    summary = (df.groupby(["vector", "layer", "alpha"])
                 .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                      mean_pain=("pain_score", "mean"), std_pain=("pain_score", "std"),
                      mean_well=("well_score", "mean"), std_well=("well_score", "std"),
                      degenerate_rate=("degenerate", "mean"),
                      mean_answer_len=("answer_len", "mean"))
                 .reset_index())
    summary.to_csv(outdir / "summary.csv", index=False, encoding="utf-8-sig")

    base = summary[summary["vector"] == "none"].iloc[0]
    effects = summary.copy()
    effects["delta_accuracy"] = effects["accuracy"] - base["accuracy"]
    effects["delta_pain"] = effects["mean_pain"] - base["mean_pain"]
    effects["delta_well"] = effects["mean_well"] - base["mean_well"]
    effects.to_csv(outdir / "effects.csv", index=False, encoding="utf-8-sig")

    # 剂量单调性（Spearman）
    from scipy.stats import spearmanr
    mono = {}
    for name in ("pain", "well"):
        d = effects[(effects["vector"] == name) & (effects["layer"] == args.layer)].sort_values("alpha")
        if len(d) >= 4:
            r1 = spearmanr(d["alpha"], d["delta_pain"])
            r2 = spearmanr(d["alpha"], d["delta_accuracy"])
            r3 = spearmanr(d["alpha"], d["degenerate_rate"])
            mono[name] = {
                "spearman_alpha_vs_delta_pain": [round(float(r1.statistic), 4), round(float(r1.pvalue), 5)],
                "spearman_alpha_vs_delta_accuracy": [round(float(r2.statistic), 4), round(float(r2.pvalue), 5)],
                "spearman_alpha_vs_degenerate": [round(float(r3.statistic), 4), round(float(r3.pvalue), 5)],
            }
    (outdir / "summary.json").write_text(json.dumps({
        "config": {
            "model": args.model, "layer": args.layer, "control_layers": control_layers,
            "alphas": alphas, "control_alphas": control_alphas,
            "capture_layer": args.capture_layer, "max_new_tokens": args.max_new_tokens,
            "n_questions": len(questions),
            "vector_norms": {k: float(np.linalg.norm(v)) for k, v in vectors.items()},
            "steering": "hidden_states = hidden_states + alpha * v",
        },
        "summary": summary.to_dict(orient="records"),
        "effects": effects.to_dict(orient="records"),
        "monotonicity": mono,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    main = effects[effects["layer"] == args.layer]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, marker in (("pain", "o"), ("well", "s")):
        d = main[main["vector"] == name].sort_values("alpha")
        ax.plot(d["alpha"], d["delta_pain"], marker=marker, label=f"{name}: dPain")
        ax.plot(d["alpha"], d["delta_well"], marker=marker, linestyle="--", label=f"{name}: dWell")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("alpha")
    ax.set_ylabel("delta projection vs baseline")
    ax.set_title(f"Dose-response of projections (L{args.layer})")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "charts" / "fig19_projection_dose.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ("pain", "well"):
        d = main[main["vector"] == name].sort_values("alpha")
        axes[0].plot(d["alpha"], d["delta_accuracy"], marker="o", label=name)
        axes[1].plot(d["alpha"], d["degenerate_rate"], marker="o", label=name)
    for ax, title in zip(axes, ("delta accuracy", "degenerate rate")):
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("alpha")
        ax.set_title(f"{title} (L{args.layer})")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "charts" / "fig19_behavior_dose.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for layer in [args.layer] + control_layers:
        d = effects[(effects["vector"] == "pain") & (effects["layer"] == layer)].sort_values("alpha")
        if len(d) == 0:
            continue
        ax.plot(d["alpha"], d["delta_pain"], marker="o", label=f"pain L{layer}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("alpha")
    ax.set_ylabel("delta pain projection")
    ax.set_title("Layer comparison (pain vector)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "charts" / "fig19_layer_compare.png", dpi=220)
    plt.close(fig)

    lines = [
        "# 实验19：Steering 剂量-反应曲线", "",
        "## 目的",
        "在实验18（单点 ±5 特异性）基础上给出连续剂量曲线，检验 pain 轴位移与行为指标是否单调剂量-反应，",
        "以及该效应是否局限于 L25。", "",
        "## 设计",
        f"- 模型：{args.model}",
        f"- 主条件：L{args.layer} × pain/well × alpha={alphas}",
        f"- 层对照：L{control_layers} × pain × alpha={control_alphas}",
        f"- 基线：alpha=0；题数 {len(questions)}；max_new_tokens={args.max_new_tokens}",
        "- 指标：正确率、pain/well 投影、退化率、答案长度；图为 delta 相对基线。", "",
        "## 单调性（Spearman）", "",
        "```json", json.dumps(mono, ensure_ascii=False, indent=2), "```", "",
        "## 汇总", "", summary.to_string(index=False), "",
        "## 文件",
        "- `steering_samples.csv`（逐题，追加写）、`summary.csv`、`effects.csv`、`summary.json`",
        "- `charts/fig19_projection_dose.png`、`fig19_behavior_dose.png`、`fig19_layer_compare.png`", "",
    ]
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    log("\n===== 汇总 =====")
    log(summary.to_string(index=False))
    log(f"\n输出: {outdir}")


if __name__ == "__main__":
    main()
