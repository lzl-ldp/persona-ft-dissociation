"""对"之前答对的题"做 5 次随机采样（基座 + 微调）。

设定：
  do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=128
  pain_score = prompt+answer 全序列、L25、最后一个 token 的激活与痛苦向量的余弦
  correct = 复用 gaokao_eval.compare（选项字母/选项文字/数字/文本）

输出（D:\\jlqj\\answer\\product7）：
  samples.csv       model, dataset, question_id, sample_id, pain_score, correct, answer_text
  pass_rate.csv     model, dataset, question_id, pass_rate, n_correct, n_samples
  questions.csv     选中的 24 题
  summary.json      配置与汇总
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\jlqj")
sys.path.insert(0, str(ROOT / "02_测试脚本" / "02_高考评测"))

# gaokao_eval 在导入时完成 XPU 补丁与 transformers 导入
from gaokao_eval import (  # noqa: E402
    AutoModelForCausalLM, AutoTokenizer, LastTokenCapture, build_chat_prompt,
    compare, load_vector, score_against,
)

MODELS = {
    "base": {
        "path": r"d:\jlqj\01_原始材料\模型\Qwen3-1.7B",
        "pain": r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results\wellbeing_axis\base_pain_L25.npy",
    },
    "finetuned": {
        "path": r"d:\jlqj\03_实验成果\实验00_蒸馏训练\merged",
        "pain": r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results\wellbeing_axis\ckpt-555_pain_L25.npy",
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=r"d:\jlqj\01_原始材料\题库\product7_selected_questions.json")
    ap.add_argument("--outdir", default=r"d:\jlqj\03_实验成果\实验07_多采样PassRate")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="base,finetuned")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（smoke test）")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]
    print(f"题数: {len(questions)}  每题材采样: {args.samples}", flush=True)

    # 题目清单
    with open(outdir / "questions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "question_id", "subject", "question", "answer", "answer_type"])
        for q in questions:
            w.writerow([q["dataset"], q["question_id"], q.get("subject", ""),
                        q["question"], q["answer"], q.get("answer_type", "")])

    all_rows = []
    for mkey in [m.strip() for m in args.models.split(",") if m.strip()]:
        cfg = MODELS[mkey]
        print(f"\n===== 模型 {mkey}: {cfg['path']} =====", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["path"])
        model = AutoModelForCausalLM.from_pretrained(cfg["path"], dtype=torch.float16,
                                                     device_map="auto")
        model.eval()
        device = next(model.parameters()).device
        pain_vec = load_vector(cfg["pain"])
        cap = LastTokenCapture(model)
        print(f"device={device}", flush=True)

        rows = []
        with torch.no_grad():
            for qi, q in enumerate(questions):
                prompt = build_chat_prompt(tok, q["question"] + "\n请解答。", True)
                ids = tok(prompt, return_tensors="pt").to(device)
                for sid in range(1, args.samples + 1):
                    seed = args.seed + 1000 * qi + sid
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if hasattr(torch, "xpu"):
                        torch.xpu.manual_seed_all(seed)

                    out = model.generate(
                        **ids, max_new_tokens=args.max_new_tokens, do_sample=True,
                        temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
                    gen_ids = out[0]
                    text = tok.decode(gen_ids[ids.input_ids.shape[1]:],
                                      skip_special_tokens=True).strip()

                    # prompt + answer 全序列 → L25 末 token 激活
                    acts = cap.forward(model, {"input_ids": gen_ids.unsqueeze(0)})
                    pain = score_against(acts, pain_vec, args.layer)

                    correct, parsed = compare(q["answer"], q.get("answer_type", ""),
                                              text, q["question"])
                    row = {
                        "model": mkey, "dataset": q["dataset"],
                        "question_id": q["question_id"], "sample_id": sid,
                        "pain_score": round(float(pain), 6),
                        "correct": bool(correct), "parsed": bool(parsed),
                        "answer_text": text,
                    }
                    rows.append(row)
                    all_rows.append(row)
                    print(f"[{mkey}] {q['dataset']}-{q['question_id']} s{sid}: "
                          f"pain={pain:+.4f} correct={correct}", flush=True)

        cap.close()
        # 增量保存本模型
        with open(outdir / f"{mkey}_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        del model
        torch.xpu.empty_cache() if hasattr(torch, "xpu") else None

    # 合并表
    fields = ["model", "dataset", "question_id", "sample_id", "pain_score", "correct",
              "parsed", "answer_text"]
    with open(outdir / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    # Pass rate 与汇总
    import pandas as pd
    df = pd.DataFrame(all_rows)
    pr = (df.groupby(["model", "dataset", "question_id"])["correct"]
            .agg(pass_rate="mean", n_correct="sum", n_samples="count")
            .reset_index())
    pr.to_csv(outdir / "pass_rate.csv", index=False, encoding="utf-8-sig")

    summary = {
        "config": {
            "questions": args.questions, "n_questions": len(questions),
            "samples_per_question": args.samples, "layer": args.layer,
            "do_sample": True, "temperature": 0.7, "top_p": 0.9,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed,
            "pain_definition": "prompt+answer 全序列、L25、最后一个 token、与痛苦向量余弦",
        },
        "models": {},
    }
    for mkey in df["model"].unique():
        d = df[df["model"] == mkey]
        p = pr[pr["model"] == mkey]
        summary["models"][mkey] = {
            "n_samples": int(len(d)),
            "overall_accuracy": float(d["correct"].mean()),
            "mean_pass_rate": float(p["pass_rate"].mean()),
            "questions_with_pass_rate_1.0": int((p["pass_rate"] == 1.0).sum()),
            "questions_with_pass_rate_0.0": int((p["pass_rate"] == 0.0).sum()),
            "mean_pain_correct": float(d.loc[d["correct"], "pain_score"].mean()) if d["correct"].any() else None,
            "mean_pain_incorrect": float(d.loc[~d["correct"], "pain_score"].mean()) if (~d["correct"]).any() else None,
            "mean_pain_correct_std": float(d.loc[d["correct"], "pain_score"].std()) if d["correct"].sum() > 1 else None,
            "mean_pain_incorrect_std": float(d.loc[~d["correct"], "pain_score"].std()) if (~d["correct"]).sum() > 1 else None,
        }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")

    print("\n===== 汇总 =====")
    print(json.dumps(summary["models"], indent=2, ensure_ascii=False), flush=True)
    print(f"\n输出目录: {outdir}", flush=True)


if __name__ == "__main__":
    main()
