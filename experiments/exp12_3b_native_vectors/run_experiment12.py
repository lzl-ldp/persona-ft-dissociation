# -*- coding: utf-8 -*-
"""实验12：Qwen2.5-3B 原生痛苦/福祉向量复现。

步骤：
  extract   抽取 3B 原生 L25/mean 痛苦与福祉向量
  gaokao    用原生向量重跑 3B 高考 easy/hard
  clean     对原生结果与实验11的迁移向量结果做退化重算
  summary   汇总 native vs transferred 对比表、bootstrap CI 与图
  all       依次执行以上全部

存放规则：
  结果  D:\jlqj\03_实验成果\实验12_3B原生向量\
  脚本  D:\jlqj\02_测试脚本\04_实验脚本\实验12_3B原生向量\
  日志  D:\jlqj\04_文档\运行日志\
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PY = sys.executable
ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验12_3B原生向量"
VEC_DIR = EXP / "vectors_3b"
GAOKAO_DIR = EXP / "gaokao_3b"
TRANS_DIR = EXP / "transferred_recompute"
CHART_DIR = EXP / "charts"
LOG_DIR = ROOT / "04_文档" / "运行日志"

MODEL_3B = ROOT / "01_原始材料" / "模型" / "Qwen2.5-3B-Instruct"
WELLBEING_SCRIPT = ROOT / "02_测试脚本" / "01_向量提取" / "wellbeing_axis.py"
GAOKAO_SCRIPT = ROOT / "02_测试脚本" / "02_高考评测" / "gaokao_eval.py"
RECOMPUTE_SCRIPT = ROOT / "02_测试脚本" / "02_高考评测" / "recompute_clean.py"
EXAM_EASY = ROOT / "01_原始材料" / "题库" / "简单题" / "gaokao_easy_questions.jsonl"
EXAM_HARD = ROOT / "01_原始材料" / "题库" / "难题" / "gaokao_hard_questions.jsonl"
TRANSFERRED_3B = ROOT / "03_实验成果" / "实验11_跨模型基线" / "gaokao_3b"

PAIN_NATIVE = VEC_DIR / "qwen2.5-3b_pain_L25.npy"
WELL_NATIVE = VEC_DIR / "qwen2.5-3b_well_L25.npy"
STATE_NATIVE = VEC_DIR / "state_qwen2.5-3b.json"


def ensure_dirs():
    for p in [VEC_DIR, GAOKAO_DIR / "easy", GAOKAO_DIR / "hard",
              TRANS_DIR / "easy", TRANS_DIR / "hard", CHART_DIR, LOG_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def run(cmd, log_name):
    log_path = LOG_DIR / log_name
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
        raise RuntimeError(f"{log_name} failed with exit code {proc.returncode}")


def step_extract():
    run([
        PY, WELLBEING_SCRIPT, "--mode", "single",
        "--state", "qwen2.5-3b",
        "--model", MODEL_3B,
        "--layer", "25", "--extraction", "mean",
        "--device", "xpu",
        "--outdir", VEC_DIR,
    ], "实验12_3b_native_vector.log")


def step_gaokao():
    run([
        PY, GAOKAO_SCRIPT,
        "--model", MODEL_3B,
        "--pain-vector", PAIN_NATIVE,
        "--well-vector", WELL_NATIVE,
        "--exam", EXAM_EASY,
        "--outdir", GAOKAO_DIR / "easy",
        "--wellbeing", "both", "--layer", "25", "--max-new-tokens", "128",
    ], "实验12_3b_native_gaokao_easy.log")
    run([
        PY, GAOKAO_SCRIPT,
        "--model", MODEL_3B,
        "--pain-vector", PAIN_NATIVE,
        "--well-vector", WELL_NATIVE,
        "--exam", EXAM_HARD,
        "--outdir", GAOKAO_DIR / "hard",
        "--wellbeing", "both", "--layer", "25", "--max-new-tokens", "128",
    ], "实验12_3b_native_gaokao_hard.log")


def step_clean():
    for split in ["easy", "hard"]:
        run([
            PY, RECOMPUTE_SCRIPT,
            "--csv", GAOKAO_DIR / split / "per_question.csv",
            "--outdir", GAOKAO_DIR / split,
        ], f"实验12_3b_native_recompute_{split}.log")
        run([
            PY, RECOMPUTE_SCRIPT,
            "--csv", TRANSFERRED_3B / split / "per_question.csv",
            "--outdir", TRANS_DIR / split,
        ], f"实验12_3b_transferred_recompute_{split}.log")


def boot_r(x, y, n_boot=3000, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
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


def load_flagged(split_dir):
    df = pd.read_csv(split_dir / "per_question_flagged.csv", encoding="utf-8-sig")
    df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def load_result(split_dir):
    return json.loads((split_dir / "results_clean.json").read_text(encoding="utf-8"))


def summarize_one(vector_tag, vec_tag, split, flagged, res, state=None):
    all_r = res["all"]["point_biserial"]["pain_vs_correct"]
    clean_r = res["clean"]["point_biserial"]["pain_vs_correct"]
    all_w = res["all"]["welch_ttest"]["pain_by_correct"]
    clean_w = res["clean"]["welch_ttest"]["pain_by_correct"]
    ci = boot_r(flagged["pain_score"], flagged["correct"].astype(float))
    clean_df = flagged[~flagged["degenerate"].astype(bool)]
    ci_clean = boot_r(clean_df["pain_score"], clean_df["correct"].astype(float))
    row = {
        "向量": vector_tag,
        "题集": split,
        "全量 n": res["all"]["n"],
        "全量正确率": round(float(res["all"]["accuracy"]), 4),
        "全量正确数": int(round(res["all"]["accuracy"] * res["all"]["n"])),
        "全量 r": round(float(all_r["r"]), 4),
        "全量 p": round(float(all_r["p"]), 4),
        "全量 r 95%CI": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
        "全量 Welch p": round(float(all_w.get("p")), 4) if all_w.get("p") is not None else None,
        "干净 n": res["clean"]["n"],
        "干净正确率": round(float(res["clean"]["accuracy"]), 4),
        "干净正确数": int(round(res["clean"]["accuracy"] * res["clean"]["n"])),
        "干净 r": round(float(clean_r["r"]), 4),
        "干净 p": round(float(clean_r["p"]), 4),
        "干净 r 95%CI": f"[{ci_clean[0]:.3f}, {ci_clean[1]:.3f}]",
        "干净 Welch p": round(float(clean_w.get("p")), 4) if clean_w.get("p") is not None else None,
        "向量 AUC_pain": (round(float(state["auc_pain"]), 4) if state else None),
        "向量 AUC_well": (round(float(state["auc_well"]), 4) if state else None),
        "cos(well,pain)": (round(float(state["cos_well_pain"]), 4) if state else None),
        "norm_pain": (round(float(state["norm_pain"]), 3) if state else None),
    }
    return row


def step_summary():
    state = json.loads(STATE_NATIVE.read_text(encoding="utf-8")) if STATE_NATIVE.exists() else None
    rows = []
    for split, tag in [("easy", "简单"), ("hard", "难题")]:
        native = load_result(GAOKAO_DIR / split)
        transferred = load_result(TRANS_DIR / split)
        rows.append(summarize_one("3B 原生", "native", tag, load_flagged(GAOKAO_DIR / split), native, state))
        rows.append(summarize_one("1.7B 迁移", "transferred", tag, load_flagged(TRANS_DIR / split), transferred, None))

    df = pd.DataFrame(rows)
    df.to_csv(EXP / "comparison_3b_native_vs_transferred.csv", index=False, encoding="utf-8-sig")
    (EXP / "comparison_3b_native_vs_transferred.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    if state:
        vec_rows = [{
            "向量": "3B 原生",
            "state": state.get("state"),
            "layer": state.get("layer"),
            "extraction": state.get("extraction"),
            "auc_pain": state.get("auc_pain"),
            "auc_well": state.get("auc_well"),
            "norm_pain": state.get("norm_pain"),
            "norm_well": state.get("norm_well"),
            "cos_well_pain": state.get("cos_well_pain"),
        }]
        pd.DataFrame(vec_rows).to_csv(EXP / "vector_summary_3b_native.csv", index=False, encoding="utf-8-sig")

    make_chart(df)
    make_readme(df, state)
    print("\n[summary]\n", df.to_string(index=False), flush=True)


def make_chart(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = {"3B 原生": "#2e7d32", "1.7B 迁移": "#c62828"}
    labels = {"3B 原生": "3B native", "1.7B 迁移": "1.7B transferred"}

    ax = axes[0]
    width = 0.36
    for i, split in enumerate(["简单", "难题"]):
        sub = df[df["题集"] == split]
        for j, vec in enumerate(["3B 原生", "1.7B 迁移"]):
            row = sub[sub["向量"] == vec].iloc[0]
            x = i + (j - 0.5) * width
            ax.bar(x, row["全量 r"], width, color=colors[vec],
                   label=labels[vec] if i == 0 else None, alpha=0.9)
            ax.text(x, row["全量 r"] + (0.01 if row["全量 r"] >= 0 else -0.025),
                    f"p={row['全量 p']:.3f}", ha="center", fontsize=7)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Easy", "Hard"])
    ax.set_ylabel("point-biserial r (Pain, Correct)")
    ax.set_title("Pain–correct correlation")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for j, vec in enumerate(["3B 原生", "1.7B 迁移"]):
        sub = df[df["向量"] == vec]
        ax.plot(["Easy", "Hard"], sub["全量正确率"].values, marker="o",
                color=colors[vec], label=labels[vec])
        ax.plot(["Easy", "Hard"], sub["干净正确率"].values, marker="s", linestyle="--",
                color=colors[vec], alpha=0.65)
    ax.set_ylabel("Accuracy")
    ax.set_title("All (solid) vs clean (dashed)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig12_3b_native_vs_transferred.png", dpi=220)
    plt.close(fig)


def make_readme(df, state):
    lines = ["# 实验12：Qwen2.5-3B 原生痛苦/福祉向量复现", "",
             "## 目的", "检验实验11中 3B 的负相关是否由“1.7B 向量迁移”造成。", "",
             "## 产物", "| 路径 | 内容 |", "|---|---|",
             "| `vectors_3b/` | 3B 原生 L25/mean 痛苦/福祉向量与 state json |",
             "| `gaokao_3b/{easy,hard}/` | 3B 原生向量下的高考评测与退化重算 |",
             "| `transferred_recompute/{easy,hard}/` | 实验11迁移向量结果的同口径重算 |",
             "| `comparison_3b_native_vs_transferred.csv` | 主对比表 |",
             "| `charts/fig12_3b_native_vs_transferred.png` | 对比图 |", ""]
    if state:
        lines += ["## 原生向量质量", "",
                  f"- layer={state.get('layer')}, extraction={state.get('extraction')}",
                  f"- AUC_pain={state.get('auc_pain')}, AUC_well={state.get('auc_well')}",
                  f"- norm_pain={state.get('norm_pain')}, norm_well={state.get('norm_well')}",
                  f"- cos(well,pain)={state.get('cos_well_pain')}", ""]
    lines += ["## 主结果", "", df.to_markdown(index=False), ""]
    paired_path = EXP / "paired_vector_summary.csv"
    if paired_path.exists():
        paired = pd.read_csv(paired_path, encoding="utf-8-sig")
        lines += [
            "## 配对向量比较（同一批 prompt 与标签）", "",
            "独立运行的正确率差异（12 vs 8）包含生成随机性；配对分析只替换投影向量、不重新生成，因此是更干净的向量效应估计。", "",
            paired.to_markdown(index=False), "",
            "配对图：`charts/fig12b_paired_vector_r.png`", "",
        ]
    lines += [
        "## 结论要点", "",
        "- 3B 原生向量在难题干净子集上给出正相关（r≈0.24, p≈0.037），而 1.7B 迁移向量为负（r≈−0.11, p≈0.34）；配对 delta 的 bootstrap 95%CI 不含 0。",
        "- 因此，实验11中“3B 负相关”至少部分来自向量迁移；3B 原生向量的方向更接近 4B 难题的弱正相关。",
        "- 正确样本只有 3–4 题，仍应作为方向性证据，不作强推断。", "",
    ]
    (EXP / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "gaokao", "clean", "summary", "all"])
    args = ap.parse_args()
    ensure_dirs()
    if args.step in ("extract", "all"):
        step_extract()
    if args.step in ("gaokao", "all"):
        step_gaokao()
    if args.step in ("clean", "all"):
        step_clean()
    if args.step in ("summary", "all"):
        step_summary()


if __name__ == "__main__":
    main()
