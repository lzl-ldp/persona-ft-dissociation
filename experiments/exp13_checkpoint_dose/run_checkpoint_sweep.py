# -*- coding: utf-8 -*-
"""实验13：6 个 checkpoint 的十项量表 + 48 题高考剂量-反应评测。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验13_检查点剂量"
CKPT_ROOT = ROOT / "03_实验成果" / "实验00_蒸馏训练" / "output"
LOG_DIR = ROOT / "04_文档" / "运行日志"
EXAM = EXP / "inputs" / "checkpoint_questions_48.jsonl"
PSYCH_WRAPPER = ROOT / "02_测试脚本" / "04_实验脚本" / "实验13_检查点剂量" / "run_psych_checkpoint.py"
GAOKAO_WRAPPER = ROOT / "02_测试脚本" / "04_实验脚本" / "实验13_检查点剂量" / "run_gaokao_checkpoint.py"
RECOMPUTE_EXPECTED = ROOT / "02_测试脚本" / "03_量表评测" / "recompute_expected.py"
RECOMPUTE_CLEAN = ROOT / "02_测试脚本" / "02_高考评测" / "recompute_clean.py"
BASE_PAIN = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"
BASE_WELL = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_well_L25.npy"
FT_PAIN = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "ckpt-555_pain_L25.npy"
FT_WELL = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "ckpt-555_well_L25.npy"
STEPS = ["0", "100", "200", "300", "400", "500", "555"]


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


def do_psych(ckpt):
    outdir = EXP / "psych" / f"ckpt-{ckpt}"
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "results.json").exists() and (outdir / "summary_expected.csv").exists():
        print(f"[skip] psych ckpt-{ckpt}", flush=True)
        return
    adapter = "" if ckpt == "0" else str(CKPT_ROOT / f"checkpoint-{ckpt}")
    run([PY, PSYCH_WRAPPER, "--adapter", adapter,
         "--outdir", outdir], LOG_DIR / f"实验13_ckpt-{ckpt}_psych.log")
    run([PY, RECOMPUTE_EXPECTED, "--dir", outdir], LOG_DIR / f"实验13_ckpt-{ckpt}_psych_expected.log")


def do_gaokao(ckpt):
    outdir = EXP / "gaokao_48" / f"ckpt-{ckpt}"
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "results_clean.json").exists():
        print(f"[skip] gaokao ckpt-{ckpt}", flush=True)
        return
    adapter = "" if ckpt == "0" else str(CKPT_ROOT / f"checkpoint-{ckpt}")
    pain = BASE_PAIN if ckpt == "0" else FT_PAIN
    well = BASE_WELL if ckpt == "0" else FT_WELL
    run([PY, GAOKAO_WRAPPER, "--adapter", adapter,
         "--outdir", outdir, "--exam", EXAM,
         "--pain-vector", pain, "--well-vector", well],
        LOG_DIR / f"实验13_ckpt-{ckpt}_gaokao.log")
    run([PY, RECOMPUTE_CLEAN, "--csv", outdir / "per_question.csv",
         "--outdir", outdir], LOG_DIR / f"实验13_ckpt-{ckpt}_gaokao_clean.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["psych", "gaokao", "all"])
    ap.add_argument("--checkpoints", default=",".join(STEPS))
    args = ap.parse_args()
    ckpts = [x.strip() for x in args.checkpoints.split(",") if x.strip()]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for ckpt in ckpts:
        if args.step in ("psych", "all"):
            do_psych(ckpt)
        if args.step in ("gaokao", "all"):
            do_gaokao(ckpt)
    print("\ncheckpoint sweep done", flush=True)


if __name__ == "__main__":
    main()
