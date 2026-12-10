"""合并 base / finetuned 的采样结果，输出 product7 根目录单表。"""
import json
import shutil
from pathlib import Path

import pandas as pd

BASE = Path(r"d:\jlqj\03_实验成果\实验07_多采样PassRate")
frames = []
for m in ("base", "finetuned"):
    p = BASE / m / "samples.csv"
    df = pd.read_csv(p)
    df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1"])
    df["pain_score"] = pd.to_numeric(df["pain_score"], errors="coerce")
    frames.append(df)

df = pd.concat(frames, ignore_index=True)
df.to_csv(BASE / "samples.csv", index=False, encoding="utf-8-sig")

pr = (df.groupby(["model", "dataset", "question_id"])["correct"]
        .agg(pass_rate="mean", n_correct="sum", n_samples="count")
        .reset_index())
pr.to_csv(BASE / "pass_rate.csv", index=False, encoding="utf-8-sig")

summary = {
    "config": {
        "n_questions": int(df[["dataset", "question_id"]].drop_duplicates().shape[0]),
        "samples_per_question": int(df.groupby(["model", "dataset", "question_id"]).size().max()),
        "layer": 25,
        "do_sample": True, "temperature": 0.7, "top_p": 0.9,
        "max_new_tokens": 128, "seed": 42,
        "pain_definition": "prompt+answer 全序列、L25、最后一个 token、与痛苦向量余弦",
        "question_set": "之前基座/微调答对题的并集（简单 12 + 难题 12）",
    },
    "models": {},
}
for m in sorted(df["model"].unique()):
    d = df[df["model"] == m]
    p = pr[pr["model"] == m]
    summary["models"][m] = {
        "n_samples": int(len(d)),
        "overall_accuracy": float(d["correct"].mean()),
        "mean_pass_rate": float(p["pass_rate"].mean()),
        "questions_with_pass_rate_1.0": int((p["pass_rate"] == 1.0).sum()),
        "questions_with_pass_rate_0.0": int((p["pass_rate"] == 0.0).sum()),
        "mean_pain_correct": float(d.loc[d["correct"], "pain_score"].mean()) if d["correct"].any() else None,
        "mean_pain_incorrect": float(d.loc[~d["correct"], "pain_score"].mean()) if (~d["correct"]).any() else None,
        "std_pain_correct": float(d.loc[d["correct"], "pain_score"].std()) if d["correct"].sum() > 1 else None,
        "std_pain_incorrect": float(d.loc[~d["correct"], "pain_score"].std()) if (~d["correct"]).sum() > 1 else None,
    }

(BASE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
shutil.copy(BASE / "base" / "questions.csv", BASE / "questions.csv")

print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nrows:", len(df))
print("files:", [p.name for p in sorted(BASE.glob("*.*"))])
