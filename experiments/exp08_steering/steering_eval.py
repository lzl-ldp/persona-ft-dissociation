"""Activation Steering 推理：基座 Qwen3-1.7B，L25，痛苦向量。

干预：hidden_states = hidden_states + alpha * v
  - 默认使用**原始**痛苦向量（L2≈158.9；L25 激活范数实测≈2400，故 alpha=1 约等于 6.6% 的扰动）
  - --normalize 则改为单位向量（扰动≈0.04%，实测对生成几乎无影响）
测量：干预后的 L25 末 token 激活 与 **原始痛苦向量** 的余弦（cosine 对缩放不变）

输出：D:\\jlqj\\answer\\product8
  steering_samples.csv / summary.csv / summary.json / charts\\*.png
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

ROOT = Path(r"d:\jlqj")
sys.path.insert(0, str(ROOT / "02_测试脚本" / "02_高考评测"))
from gaokao_eval import (  # noqa: E402
    AutoModelForCausalLM, AutoTokenizer, build_chat_prompt, compare, load_vector,
)


def degeneration_metrics(text):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"d:\jlqj\01_原始材料\模型\Qwen3-1.7B")
    ap.add_argument("--pain-vector", default=r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results\wellbeing_axis\base_pain_L25.npy")
    ap.add_argument("--questions", default=r"d:\jlqj\01_原始材料\题库\product7_selected_questions.json")
    ap.add_argument("--outdir", default=r"d:\jlqj\03_实验成果\实验08_激活引导")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--alphas", default="-5,-2,-1,0,1,2,5")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--normalize", action="store_true",
                    help="把向量归一化为单位向量（默认用原始向量，范数约 159）")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    alphas = [float(x) for x in args.alphas.split(",") if x.strip() != ""]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    print(f"模型: {args.model}", flush=True)
    print(f"题数: {len(questions)}  alphas={alphas}  layer={args.layer}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device

    v_raw_np = load_vector(args.pain_vector).astype(np.float32)
    raw_norm = float(np.linalg.norm(v_raw_np))
    v_raw = torch.tensor(v_raw_np, dtype=torch.float32, device=device)
    scale = 1.0 / max(raw_norm, 1e-8) if args.normalize else 1.0
    v_steer = v_raw * scale
    print(f"device={device}  raw_norm={raw_norm:.3f}  normalized={args.normalize}  "
          f"effective_norm={float(v_steer.norm()):.4f}", flush=True)

    layers = model.model.layers
    if not (0 <= args.layer < len(layers)):
        raise ValueError(f"layer {args.layer} 超出范围 [0, {len(layers)-1}]")
    target = layers[args.layer]

    rows = []
    captured = {}

    for alpha in alphas:
        print(f"\n===== alpha = {alpha:+.2f} =====", flush=True)

        def steering_hook(module, inputs, output, _alpha=alpha, _v=v_steer):
            add = (_alpha * _v).to(dtype=torch.float16)
            if isinstance(output, tuple):
                hs = output[0] + add
                return (hs,) + output[1:]
            return output + add

        def capture_hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured["act"] = hs[:, -1, :].detach()

        h_steer = target.register_forward_hook(steering_hook)
        h_cap = target.register_forward_hook(capture_hook)

        with torch.no_grad():
            for q in questions:
                prompt = build_chat_prompt(tok, q["question"] + "\n请解答。", True)
                ids = tok(prompt, return_tensors="pt").to(device)

                gen = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, pad_token_id=tok.eos_token_id)
                gen_ids = gen[0]
                text = tok.decode(gen_ids[ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

                # 干预后的 L25 末 token 激活（再前向一次全序列）
                captured.clear()
                model(input_ids=gen_ids.unsqueeze(0))
                act = captured["act"][0]
                pain = float(F.cosine_similarity(act, v_raw, dim=0))

                correct, _ = compare(q["answer"], q.get("answer_type", ""), text, q["question"])
                deg = degeneration_metrics(text)
                row = {
                    "alpha": alpha, "dataset": q["dataset"], "question_id": q["question_id"],
                    "pain_score": round(pain, 6), "correct": bool(correct),
                    "degenerate": deg["degenerate"], "answer_len": len(text),
                    "answer_text": text,
                }
                rows.append(row)
                print(f"[a={alpha:+.1f}] {q['dataset']}-{q['question_id']}: "
                      f"pain={pain:+.4f} correct={correct} degen={deg['degenerate']}", flush=True)

        h_steer.remove()
        h_cap.remove()

    # CSV
    fields = ["alpha", "dataset", "question_id", "pain_score", "correct", "degenerate",
              "answer_len", "answer_text"]
    with open(outdir / "steering_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # 汇总
    import pandas as pd
    df = pd.DataFrame(rows)
    summary = (df.groupby("alpha")
                 .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                      mean_pain=("pain_score", "mean"), std_pain=("pain_score", "std"),
                      degenerate_rate=("degenerate", "mean"),
                      mean_answer_len=("answer_len", "mean"))
                 .reset_index())
    summary.to_csv(outdir / "summary.csv", index=False, encoding="utf-8-sig")
    (outdir / "summary.json").write_text(json.dumps({
        "config": {
            "model": args.model, "pain_vector": args.pain_vector,
            "layer": args.layer, "alphas": alphas,
            "normalized": args.normalize, "raw_norm": raw_norm,
            "effective_norm": float(v_steer.norm()),
            "max_new_tokens": args.max_new_tokens, "do_sample": False,
            "n_questions": len(questions),
            "steering": "hidden_states = hidden_states + alpha * v (L%d)" % args.layer,
            "pain_measure": "post-steering L%d last-token activation · raw pain vector" % args.layer,
        },
        "summary": summary.to_dict(orient="records"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== 汇总 =====")
    print(summary.to_string(index=False), flush=True)
    print(f"\n输出目录: {outdir}", flush=True)


if __name__ == "__main__":
    main()
