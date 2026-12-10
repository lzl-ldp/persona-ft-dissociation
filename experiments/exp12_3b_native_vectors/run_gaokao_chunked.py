# -*- coding: utf-8 -*-
"""实验12：3B 原生向量的分块高考评测。

XPU 在长序列连续生成时可能驱动级崩溃，因此把 212 题拆成小块，
每块独立进程加载模型，最后合并 per_question.csv 并做退化重算。
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

PY = sys.executable
ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验12_3B原生向量"
VEC_DIR = EXP / "vectors_3b"
GAOKAO_DIR = EXP / "gaokao_3b"
CHUNK_DIR = EXP / "chunks"
RUN_DIR = EXP / "chunk_runs"
LOG_DIR = ROOT / "04_文档" / "运行日志"

MODEL_3B = ROOT / "01_原始材料" / "模型" / "Qwen2.5-3B-Instruct"
GAOKAO_SCRIPT = ROOT / "02_测试脚本" / "02_高考评测" / "gaokao_eval.py"
RECOMPUTE_SCRIPT = ROOT / "02_测试脚本" / "02_高考评测" / "recompute_clean.py"
EXAM = {
    "easy": ROOT / "01_原始材料" / "题库" / "简单题" / "gaokao_easy_questions.jsonl",
    "hard": ROOT / "01_原始材料" / "题库" / "难题" / "gaokao_hard_questions.jsonl",
}
PAIN_NATIVE = VEC_DIR / "qwen2.5-3b_pain_L25.npy"
WELL_NATIVE = VEC_DIR / "qwen2.5-3b_well_L25.npy"


def run(cmd, log_path):
    print(f"\n[run] {' '.join(str(x) for x in cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(x) for x in cmd) + "\n\n")
        f.flush()
        proc = subprocess.Popen(
            [str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        proc.wait()
        f.write(f"\n\nexit_code={proc.returncode}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"{log_path.name} failed with exit code {proc.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["easy", "hard"])
    ap.add_argument("--chunk-size", type=int, default=28)
    args = ap.parse_args()

    split = args.split
    CHUNK_DIR.joinpath(split).mkdir(parents=True, exist_ok=True)
    RUN_DIR.joinpath(split).mkdir(parents=True, exist_ok=True)
    GAOKAO_DIR.joinpath(split).mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    lines = [ln for ln in EXAM[split].read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunks = [lines[i:i + args.chunk_size] for i in range(0, len(lines), args.chunk_size)]
    print(f"{split}: {len(lines)} 题 -> {len(chunks)} 块，每块 <= {args.chunk_size}", flush=True)

    csvs = []
    for idx, chunk in enumerate(chunks, start=1):
        exam_path = CHUNK_DIR / split / f"chunk_{idx:02d}.jsonl"
        exam_path.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        outdir = RUN_DIR / split / f"chunk_{idx:02d}"
        outdir.mkdir(parents=True, exist_ok=True)
        csv_path = outdir / "per_question.csv"
        if csv_path.exists():
            print(f"[skip] chunk {idx:02d} already has per_question.csv", flush=True)
            csvs.append(csv_path)
            continue
        log_name = f"实验12_3b_native_gaokao_{split}_chunk{idx:02d}.log"
        run([
            PY, GAOKAO_SCRIPT,
            "--model", MODEL_3B,
            "--pain-vector", PAIN_NATIVE,
            "--well-vector", WELL_NATIVE,
            "--exam", exam_path,
            "--outdir", outdir,
            "--wellbeing", "both", "--layer", "25", "--max-new-tokens", "128",
        ], LOG_DIR / log_name)
        if not csv_path.exists():
            raise RuntimeError(f"chunk {idx:02d} did not produce per_question.csv")
        csvs.append(csv_path)

    merged = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in csvs], ignore_index=True)
    merged = merged.drop_duplicates(subset=["question_id"]).sort_values("question_id")
    merged_path = GAOKAO_DIR / split / "per_question.csv"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
    print(f"merged -> {merged_path} ({len(merged)} rows)", flush=True)

    run([
        PY, RECOMPUTE_SCRIPT,
        "--csv", merged_path,
        "--outdir", GAOKAO_DIR / split,
    ], LOG_DIR / f"实验12_3b_native_recompute_{split}.log")


if __name__ == "__main__":
    main()
