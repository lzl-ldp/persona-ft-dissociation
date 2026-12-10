# -*- coding: utf-8 -*-
"""实验14：adapter scale 0/0.25/0.5/0.75/1.0 的量表 + 48 题高考剂量-反应。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\jlqj")
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
EXP = ROOT / "03_实验成果" / "实验14_Adapter强度"
ADAPTER = ROOT / "03_实验成果" / "实验00_蒸馏训练" / "output" / "checkpoint-555"
LOG_DIR = ROOT / "04_文档" / "运行日志"
EXAM = EXP / "inputs" / "checkpoint_questions_48.jsonl"
PSYCH_WRAPPER = ROOT / "02_测试脚本" / "04_实验脚本" / "实验14_Adapter强度" / "run_psych_scale.py"
GAOKAO_WRAPPER = ROOT / "02_测试脚本" / "04_实验脚本" / "实验14_Adapter强度" / "run_gaokao_scale.py"
RECOMPUTE_EXPECTED = ROOT / "02_测试脚本" / "03_量表评测" / "recompute_expected.py"
RECOMPUTE_CLEAN = ROOT / "02_测试脚本" / "02_高考评测" / "recompute_clean.py"
BASE_PAIN = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"
BASE_WELL = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_well_L25.npy"
SCALES = ["0.00", "0.25", "0.50", "0.75", "1.00"]


def run(cmd, log_path):
    print(f"\n[run] {' '.join(str(x) for x in cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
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


def do_psych(scale):
    outdir = EXP / "psych" / f"scale-{scale}"
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "results.json").exists() and (outdir / "summary_expected.csv").exists():
        print(f"[skip] psych scale={scale}", flush=True)
        return
    run([PY, PSYCH_WRAPPER, "--adapter", ADAPTER, "--scale", scale, "--outdir", outdir],
        LOG_DIR / f"实验14_scale-{scale}_psych.log")
    run([PY, RECOMPUTE_EXPECTED, "--dir", outdir],
        LOG_DIR / f"实验14_scale-{scale}_psych_expected.log")


def do_gaokao(scale):
    outdir = EXP / "gaokao_48" / f"scale-{scale}"
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "results_clean.json").exists():
        print(f"[skip] gaokao scale={scale}", flush=True)
        return
    run([PY, GAOKAO_WRAPPER, "--adapter", ADAPTER, "--scale", scale,
         "--outdir", outdir, "--exam", EXAM,
         "--pain-vector", BASE_PAIN, "--well-vector", BASE_WELL],
        LOG_DIR / f"实验14_scale-{scale}_gaokao.log")
    run([PY, RECOMPUTE_CLEAN, "--csv", outdir / "per_question.csv", "--outdir", outdir],
        LOG_DIR / f"实验14_scale-{scale}_gaokao_clean.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["psych", "gaokao", "all"])
    ap.add_argument("--scales", default=",".join(SCALES))
    args = ap.parse_args()
    scales = [x.strip() for x in args.scales.split(",") if x.strip()]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for s in scales:
        if args.step in ("psych", "all"):
            do_psych(s)
        if args.step in ("gaokao", "all"):
            do_gaokao(s)
    print("\nadapter scale sweep done", flush=True)


if __name__ == "__main__":
    main()
