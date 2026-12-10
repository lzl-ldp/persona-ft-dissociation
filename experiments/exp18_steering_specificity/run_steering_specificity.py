# -*- coding: utf-8 -*-
"""实验18：Steering 特异性与层扫描。

设计：
- 向量：pain、well、random（同范数随机）、orth_pain（去掉 well 方向后同范数）
- 层：L20/L24/L25/L27
- 剂量：alpha = -5 / +5（原始向量，范数约 159）
- 归一化对照：pain 向量单位化后 alpha = -5 / +5（L25）
- 题目：product7_selected_questions.json（24 题）

指标：accuracy、pain 投影、well 投影、退化率、答案长度；并计算相对 alpha=0 的
delta 与 specificity index。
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
    return {"degenerate": bool(max_line >= 4 or max_ngram >= 4 or d2 < 0.15),
            "max_line_repeat": int(max_line), "max_6gram_repeat": int(max_ngram),
            "distinct2": round(float(d2), 4)}


def make_vectors(pain: np.ndarray, well: np.ndarray, seed: int = 42) -> dict:
    pain = pain.astype(np.float32)
    well = well.astype(np.float32)
    pnorm = float(np.linalg.norm(pain))
    wnorm = float(np.linalg.norm(well))
    rng = np.random.default_rng(seed)
    random = rng.normal(size=pain.shape).astype(np.float32)
    random *= pnorm / max(float(np.linalg.norm(random)), 1e-8)
    orth = pain - float(pain @ well) / max(float(well @ well), 1e-8) * well
    orth *= pnorm / max(float(np.linalg.norm(orth)), 1e-8)
    return {
        "pain": pain,
        "well": well,
        "random": random,
        "orth_pain": orth,
        "norm": {"pain": pnorm, "well": wnorm,
                 "random": float(np.linalg.norm(random)),
                 "orth_pain": float(np.linalg.norm(orth))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"))
    ap.add_argument("--pain-vector", default=str(ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"))
    ap.add_argument("--well-vector", default=str(ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_well_L25.npy"))
    ap.add_argument("--questions", default=str(ROOT / "01_原始材料" / "题库" / "product7_selected_questions.json"))
    ap.add_argument("--outdir", default=str(ROOT / "03_实验成果" / "实验18_Steering特异性"))
    ap.add_argument("--layers", default="20,24,25,27")
    ap.add_argument("--alphas", default="-5,5")
    ap.add_argument("--vectors", default="pain,well,random,orth_pain")
    ap.add_argument("--capture-layer", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-normalized-check", action="store_true")
    ap.add_argument("--design", choices=["full", "specificity"], default="specificity",
                    help="specificity: L25 全向量 ±5 + L20/L27 的 pain/random 层扫描；full: 全矩阵")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    charts = outdir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    vector_names = [x.strip() for x in args.vectors.split(",") if x.strip()]

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    log(f"模型: {args.model}")
    log(f"题数: {len(questions)} layers={layers} alphas={alphas} vectors={vector_names}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    log(f"设备={device}")

    pain_np = load_vector(args.pain_vector)
    well_np = load_vector(args.well_vector)
    if pain_np.shape != well_np.shape:
        raise ValueError(f"向量维度不一致: {pain_np.shape} vs {well_np.shape}")
    vectors = make_vectors(pain_np, well_np)
    log("向量范数: " + json.dumps(vectors["norm"], ensure_ascii=False))

    pain_vec = torch.tensor(vectors["pain"], dtype=torch.float32, device=device)
    well_vec = torch.tensor(vectors["well"], dtype=torch.float32, device=device)
    total_layers = len(model.model.layers)
    if not all(0 <= x < total_layers for x in layers + [args.capture_layer]):
        raise ValueError(f"层超界: layers={layers}, capture={args.capture_layer}, total={total_layers}")

    rows = []

    def run_condition(vector_name: str, layer: int, alpha: float, normalized: bool) -> None:
        if vector_name == "none":
            v = None
        else:
            v_np = vectors[vector_name].astype(np.float32)
            if normalized:
                v_np = v_np / max(float(np.linalg.norm(v_np)), 1e-8)
            v = torch.tensor(v_np, dtype=torch.float32, device=device)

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
        tag = f"{vector_name}/L{layer}/a{alpha:+.0f}" + ("/norm" if normalized else "")
        log(f"\n===== {tag} =====")

        try:
            for q in questions:
                prompt = build_chat_prompt(tok, q["question"] + "\n请解答。", True)
                ids = tok(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    gen = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                         do_sample=False, pad_token_id=tok.eos_token_id)
                gen_ids = gen[0]
                text = tok.decode(gen_ids[ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

                act = captured["act"][0]
                pain_score = float(F.cosine_similarity(act, pain_vec, dim=0))
                well_score = float(F.cosine_similarity(act, well_vec, dim=0))
                correct, _ = compare(q["answer"], q.get("answer_type", ""), text, q["question"])
                deg = degeneration_metrics(text)
                rows.append({
                    "vector": vector_name, "layer": layer, "alpha": alpha,
                    "normalized": bool(normalized), "dataset": q["dataset"],
                    "question_id": q["question_id"], "subject": q.get("subject", ""),
                    "correct": bool(correct), "pain_score": round(pain_score, 6),
                    "well_score": round(well_score, 6), "degenerate": deg["degenerate"],
                    "answer_len": len(text), "answer_text": text,
                })
                log(f"[{q['dataset']}-{q['question_id']}] pain={pain_score:+.4f} "
                    f"well={well_score:+.4f} correct={correct} degen={deg['degenerate']}")
        finally:
            h_steer.remove()
            h_cap.remove()

    # 基线：不干预
    run_condition("none", args.capture_layer, 0.0, False)

    if args.design == "specificity":
        # L25：所有向量的剂量/特异性对照
        for name in vector_names:
            for alpha in alphas:
                run_condition(name, args.capture_layer, alpha, False)
        # 层扫描：pain 与 random 在早期/后期层
        for layer in [x for x in layers if x != args.capture_layer]:
            for name in ("pain", "random"):
                if name in vector_names:
                    for alpha in alphas:
                        run_condition(name, layer, alpha, False)
    else:
        for name in vector_names:
            for layer in layers:
                for alpha in alphas:
                    run_condition(name, layer, alpha, False)
        if not args.no_normalized_check:
            for alpha in alphas:
                run_condition("pain", args.capture_layer, alpha, True)

    # CSV
    fields = ["vector", "layer", "alpha", "normalized", "dataset", "question_id", "subject",
              "correct", "pain_score", "well_score", "degenerate", "answer_len", "answer_text"]
    with open(outdir / "steering_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    import pandas as pd
    df = pd.DataFrame(rows)
    summary = (df.groupby(["vector", "layer", "alpha", "normalized"])
                 .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                      mean_pain=("pain_score", "mean"), std_pain=("pain_score", "std"),
                      mean_well=("well_score", "mean"), std_well=("well_score", "std"),
                      degenerate_rate=("degenerate", "mean"),
                      mean_answer_len=("answer_len", "mean"))
                 .reset_index())
    summary.to_csv(outdir / "summary.csv", index=False, encoding="utf-8-sig")

    base = summary[(summary["vector"] == "none")].iloc[0]
    effects = summary.copy()
    effects["delta_accuracy"] = effects["accuracy"] - base["accuracy"]
    effects["delta_pain"] = effects["mean_pain"] - base["mean_pain"]
    effects["delta_well"] = effects["mean_well"] - base["mean_well"]
    effects["specificity_pain"] = (effects["delta_pain"].abs()
                                   / (effects["delta_well"].abs() + 1e-6))
    effects["specificity_well"] = (effects["delta_well"].abs()
                                   / (effects["delta_pain"].abs() + 1e-6))
    effects.to_csv(outdir / "effects.csv", index=False, encoding="utf-8-sig")
    (outdir / "summary.json").write_text(json.dumps({
        "config": {
            "model": args.model, "pain_vector": args.pain_vector, "well_vector": args.well_vector,
            "layers": layers, "alphas": alphas, "vectors": vector_names,
            "capture_layer": args.capture_layer, "max_new_tokens": args.max_new_tokens,
            "n_questions": len(questions), "vector_norms": vectors["norm"],
            "steering": "hidden_states = hidden_states + alpha * v",
        },
        "summary": summary.to_dict(orient="records"),
        "effects": effects.to_dict(orient="records"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, alpha in zip(axes, alphas):
        sub = effects[(effects["alpha"] == alpha) & (~effects["normalized"])]
        for name in vector_names:
            d = sub[sub["vector"] == name].sort_values("layer")
            ax.plot(d["layer"], d["delta_accuracy"], marker="o", label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("steering layer")
        ax.set_ylabel("delta accuracy vs baseline")
        ax.set_title(f"alpha={alpha:+.0f}")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "charts" / "fig18_accuracy_by_layer.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, alpha in zip(axes, alphas):
        sub = effects[(effects["alpha"] == alpha) & (~effects["normalized"])]
        for name in vector_names:
            d = sub[sub["vector"] == name].sort_values("layer")
            ax.plot(d["layer"], d["delta_pain"], marker="o", label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("steering layer")
        ax.set_ylabel("delta pain projection")
        ax.set_title(f"alpha={alpha:+.0f}")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "charts" / "fig18_pain_shift_by_layer.png", dpi=220)
    plt.close(fig)

    l25 = effects[(effects["layer"] == args.capture_layer) & (~effects["normalized"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{r.vector}\na={r.alpha:+.0f}" for r in l25.itertuples()]
    x = np.arange(len(l25))
    ax.bar(x - 0.2, l25["specificity_pain"], 0.4, label="pain specificity")
    ax.bar(x + 0.2, l25["specificity_well"], 0.4, label="well specificity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=8)
    ax.set_ylabel("|delta target| / |delta other|")
    ax.set_title("L25 specificity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    (outdir / "charts").mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "charts" / "fig18_specificity_L25.png", dpi=220)
    plt.close(fig)

    # README
    lines = [
        "# 实验18：Steering 特异性与层扫描", "",
        "## 目的",
        "检验 Pain 向量的行为效应是否具有向量特异性和层特异性，排除“任意同范数扰动都会改变行为”。", "",
        "## 设计",
        f"- 模型：{args.model}",
        f"- 向量：{', '.join(vector_names)}（random 与 pain 同范数；orth_pain 去掉 well 方向后同范数）。",
        f"- 层：{layers}；剂量：alpha={alphas}；capture layer={args.capture_layer}。",
        f"- 题目：{len(questions)} 题；max_new_tokens={args.max_new_tokens}。",
        f"- 归一化对照：pain 单位向量，alpha={alphas}，L{args.capture_layer}。", "",
        "## 汇总", "", summary.to_string(index=False), "",
        "## 文件",
        "- `steering_samples.csv`、`summary.csv`、`effects.csv`、`summary.json`",
        "- `charts/fig18_accuracy_by_layer.png`、`fig18_pain_shift_by_layer.png`、`fig18_specificity_L25.png`", "",
    ]
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")

    log("\n===== 汇总 =====")
    log(summary.to_string(index=False))
    log(f"\n输出: {outdir}")


if __name__ == "__main__":
    main()
