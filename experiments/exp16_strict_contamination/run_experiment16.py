# -*- coding: utf-8 -*-
"""实验16：严格判定、训练语料污染检查、bootstrap 与 FDR。

输入（已有产物，不重新生成）：
- FT: 实验01_微调高考评测/easy|hard/per_question.csv
- base: 实验05_基座高考评测/easy|hard/per_question.csv
- SFT 语料: 01_原始材料/训练语料/半亩薪_distill.jsonl

输出：
- per_question_strict.csv / summary_accuracy.csv
- judge_disagreement.csv（供人工抽查）
- bootstrap_summary.csv / fdr_summary.csv
- contamination_questions.csv / contamination_scales.csv / contamination_summary.csv
- charts/fig16_*.png / README.md
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验16_严判与污染"
CHARTS = EXP / "charts"
TRAIN = ROOT / "01_原始材料" / "训练语料" / "半亩薪_distill.jsonl"
SOURCES = {
    "ft": {
        "easy": ROOT / "03_实验成果" / "实验01_微调高考评测" / "easy" / "per_question.csv",
        "hard": ROOT / "03_实验成果" / "实验01_微调高考评测" / "hard" / "per_question.csv",
    },
    "base": {
        "easy": ROOT / "03_实验成果" / "实验05_基座高考评测" / "easy" / "per_question.csv",
        "hard": ROOT / "03_实验成果" / "实验05_基座高考评测" / "hard" / "per_question.csv",
    },
}
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")
LETTER_RE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")


def log(msg: str) -> None:
    print(msg, flush=True)


def norm_text(s: str) -> str:
    s = str(s).replace("−", "-").replace("×", "*").replace("÷", "/")
    return re.sub(r"[\s，。；：、（）()【】\[\]<>《》\"'`~!@#$%^&*_+=|\\/?:;.,-]", "", s).lower()


def to_number(token: str):
    token = token.strip().replace(" ", "")
    try:
        if "/" in token:
            a, b = token.split("/")
            return float(a) / float(b) if float(b) != 0 else None
        return float(token)
    except Exception:
        return None


def strict_letter(text: str, answer: str):
    text = str(text)
    hits = []
    for pat in (
        r"(?:答案|正确答案|最终答案|故选|应选|所以选|故选择|选择)\s*[:：]?\s*([A-D])",
        r"(?:选|答案为)\s*([A-D])(?![A-Za-z])",
    ):
        hits += re.findall(pat, text, flags=re.I)
    if hits:
        got = hits[-1].upper()
        return got == str(answer).strip().upper(), f"explicit:{got}"
    letters = LETTER_RE.findall(text)
    distinct = sorted({x.upper() for x in letters})
    if len(distinct) == 1:
        return distinct[0] == str(answer).strip().upper(), f"single:{distinct[0]}"
    return False, f"ambiguous_letters:{distinct[:8]}"


def strict_number(text: str, answer: str):
    text = str(text).replace("−", "-")
    target = to_number(str(answer))
    if target is None:
        return False, "bad_target"
    explicit = []
    for pat in (
        r"(?:答案|正确答案|最终答案|结果为|结果是|所以|故)\s*[:：]?\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)",
        r"\\boxed\{\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)\s*\}",
    ):
        explicit += re.findall(pat, text)
    if explicit:
        vals = [to_number(x) for x in explicit]
        ok = any(v is not None and abs(v - target) < 1e-6 for v in vals)
        return ok, f"explicit:{explicit[-1]}"
    nums = NUM_RE.findall(text)
    vals = sorted({round(v, 8) for v in (to_number(x) for x in nums) if v is not None})
    if len(vals) == 1:
        return abs(vals[0] - target) < 1e-6, f"single:{vals[0]}"
    return False, f"ambiguous_numbers:{len(vals)}"


def strict_text(text: str, answer: str):
    target = norm_text(answer)
    body = norm_text(text)
    if not target:
        return False, "empty_target"
    tail = body[-180:]
    pos = tail.rfind(target)
    if pos < 0:
        return False, "not_in_tail"
    prefix = tail[max(0, pos - 14):pos]
    if re.search(r"(不是|并非|不对|错误|不能|未必)", prefix):
        return False, "negated_near_target"
    return True, "tail_match"


def strict_judge(row) -> tuple[bool, str]:
    atype = str(row["answer_type"]).strip()
    if atype == "letter":
        return strict_letter(row["answer_text"], row["answer"])
    if atype == "number":
        return strict_number(row["answer_text"], row["answer"])
    return strict_text(row["answer_text"], row["answer"])


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def bootstrap_paired_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)))


def bootstrap_r(x: np.ndarray, y: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xx, yy = x[idx], y[idx]
        if np.std(xx) == 0 or np.std(yy) == 0:
            continue
        vals.append(float(np.corrcoef(xx, yy)[0, 1]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        val = min(prev, pvals[idx] * m / (m - rank + 1))
        q[idx] = val
        prev = val
    return list(np.clip(q, 0, 1))


def load_rows() -> pd.DataFrame:
    frames = []
    for model, ds_map in SOURCES.items():
        for dataset, path in ds_map.items():
            df = pd.read_csv(path, encoding="utf-8-sig")
            df["model"] = model
            df["dataset"] = dataset
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    judged = df.apply(lambda r: strict_judge(r), axis=1, result_type="expand")
    df["correct_lenient"] = df["correct"].astype(bool)
    df["correct_strict"] = judged[0].astype(bool)
    df["strict_reason"] = judged[1]
    return df


def accuracy_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(["model", "dataset", "answer_type"]):
        model, dataset, atype = keys
        n = len(g)
        a = g["correct_lenient"].to_numpy(dtype=float)
        b = g["correct_strict"].to_numpy(dtype=float)
        rows.append({
            "model": model, "dataset": dataset, "answer_type": atype, "n": n,
            "lenient_acc": round(float(a.mean()), 4),
            "strict_acc": round(float(b.mean()), 4),
            "delta_strict_minus_lenient": round(float(b.mean() - a.mean()), 4),
            "flip_true_to_false": int(((a == 1) & (b == 0)).sum()),
            "flip_false_to_true": int(((a == 0) & (b == 1)).sum()),
        })
    return pd.DataFrame(rows).sort_values(["model", "dataset", "answer_type"])


def stats_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for keys, g in df.groupby(["model", "dataset"]):
        model, dataset = keys
        a = g["correct_lenient"].to_numpy(dtype=float)
        b = g["correct_strict"].to_numpy(dtype=float)
        pain = g["pain_score"].to_numpy(dtype=float)
        a_ci = bootstrap_ci(a)
        b_ci = bootstrap_ci(b)
        d_ci = bootstrap_paired_delta(a, b)
        r_len, p_len = stats.pointbiserialr(a, pain)
        r_str, p_str = stats.pointbiserialr(b, pain)
        r_len_ci = bootstrap_r(pain, a)
        r_str_ci = bootstrap_r(pain, b)
        rows.append({
            "model": model, "dataset": dataset, "n": len(g),
            "lenient_acc": round(float(a.mean()), 4),
            "lenient_acc_ci_low": round(a_ci[0], 4), "lenient_acc_ci_high": round(a_ci[1], 4),
            "strict_acc": round(float(b.mean()), 4),
            "strict_acc_ci_low": round(b_ci[0], 4), "strict_acc_ci_high": round(b_ci[1], 4),
            "delta_acc": round(float(b.mean() - a.mean()), 4),
            "delta_acc_ci_low": round(d_ci[0], 4), "delta_acc_ci_high": round(d_ci[1], 4),
            "r_lenient": round(float(r_len), 4), "p_lenient": round(float(p_len), 4),
            "r_lenient_ci_low": round(r_len_ci[0], 4), "r_lenient_ci_high": round(r_len_ci[1], 4),
            "r_strict": round(float(r_str), 4), "p_strict": round(float(p_str), 4),
            "r_strict_ci_low": round(r_str_ci[0], 4), "r_strict_ci_high": round(r_str_ci[1], 4),
        })
    summary = pd.DataFrame(rows).sort_values(["model", "dataset"])
    fdr = summary.melt(
        id_vars=["model", "dataset", "n"],
        value_vars=["p_lenient", "p_strict"],
        var_name="judge", value_name="p",
    )
    fdr["judge"] = fdr["judge"].str.replace("p_", "", regex=False)
    fdr["q_fdr"] = bh_fdr(fdr["p"].tolist())
    fdr["q_fdr"] = fdr["q_fdr"].round(4)
    return summary, fdr


def contamination() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_norm = []
    with open(TRAIN, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for msg in obj.get("messages", []):
                train_norm.append(norm_text(msg.get("content", "")))
    train_text = "".join(train_norm)
    train_grams = {train_text[i:i + 8] for i in range(max(0, len(train_text) - 7))}

    def overlap(text: str):
        t = norm_text(text)
        if not t:
            return 0, False, False, True
        if len(t) < 8:
            # 过短条目（如 LES 的“结婚”“失业”）的精确匹配没有污染含义
            return 0, False, False, True
        grams = [t[i:i + 8] for i in range(len(t) - 7)]
        hits = sum(1 for g in grams if g in train_grams)
        exact = t in train_text
        return hits, hits > 0, exact, False

    # 题目：按 dataset/question_id 去重
    qrows = []
    seen = set()
    for model, ds_map in SOURCES.items():
        for dataset, path in ds_map.items():
            df = pd.read_csv(path, encoding="utf-8-sig")
            for r in df.itertuples():
                key = (dataset, int(r.question_id))
                if key in seen:
                    continue
                seen.add(key)
                hits, any_hit, exact, short = overlap(r.question)
                qrows.append({"dataset": dataset, "question_id": int(r.question_id),
                              "answer_type": r.answer_type, "hits_8gram": hits,
                              "any_overlap": any_hit, "exact": exact, "short_item": short})
    qdf = pd.DataFrame(qrows)

    # 量表条目
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "psych_assessment", str(ROOT / "02_测试脚本" / "03_量表评测" / "psych_assessment.py"))
    pa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pa)
    srows = []
    for inst in pa.INSTRUMENTS:
        if inst["mode"] not in ("yesno", "likert", "les"):
            continue
        for it in inst["items"]:
            hits, any_hit, exact, short = overlap(it["text"])
            srows.append({"instrument": inst["key"], "item_id": it["id"], "item": it["text"],
                          "hits_8gram": hits, "any_overlap": any_hit, "exact": exact,
                          "short_item": short})
    sdf = pd.DataFrame(srows)

    summ = []
    for name, d in (("questions", qdf), ("scales", sdf)):
        summ.append({
            "target_type": name, "n": len(d),
            "short_items": int(d["short_item"].sum()),
            "any_overlap": int(d["any_overlap"].sum()),
            "exact": int(d["exact"].sum()),
            "mean_hits": round(float(d["hits_8gram"].mean()), 3),
            "max_hits": int(d["hits_8gram"].max()) if len(d) else 0,
        })
    return qdf, sdf, pd.DataFrame(summ)


def main() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    df = load_rows()
    df.to_csv(EXP / "per_question_strict.csv", index=False, encoding="utf-8-sig")
    acc = accuracy_summary(df)
    acc.to_csv(EXP / "summary_accuracy.csv", index=False, encoding="utf-8-sig")
    summary, fdr = stats_summary(df)
    summary.to_csv(EXP / "bootstrap_summary.csv", index=False, encoding="utf-8-sig")
    fdr.to_csv(EXP / "fdr_summary.csv", index=False, encoding="utf-8-sig")

    disagree = df[df["correct_lenient"] != df["correct_strict"]].copy()
    disagree["answer_text"] = disagree["answer_text"].astype(str).str.slice(0, 500)
    disagree[["model", "dataset", "question_id", "answer_type", "answer",
              "correct_lenient", "correct_strict", "strict_reason", "answer_text"]] \
        .to_csv(EXP / "judge_disagreement.csv", index=False, encoding="utf-8-sig")

    qdf, sdf, csum = contamination()
    qdf.to_csv(EXP / "contamination_questions.csv", index=False, encoding="utf-8-sig")
    sdf.to_csv(EXP / "contamination_scales.csv", index=False, encoding="utf-8-sig")
    csum.to_csv(EXP / "contamination_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{m}-{d}" for m, d in zip(acc["model"], acc["dataset"])]
    x = np.arange(len(acc))
    w = 0.36
    ax.bar(x - w / 2, acc["lenient_acc"], w, label="lenient")
    ax.bar(x + w / 2, acc["strict_acc"], w, label="strict")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Experiment 16: lenient vs strict judge")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig16_accuracy.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, judge in zip(axes, ["lenient", "strict"]):
        sub = summary.copy()
        x = np.arange(len(sub))
        r = sub[f"r_{judge}"].to_numpy()
        lo = sub[f"r_{judge}_ci_low"].to_numpy()
        hi = sub[f"r_{judge}_ci_high"].to_numpy()
        ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="o", capsize=3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}-{d}" for m, d in zip(sub["model"], sub["dataset"])], rotation=0)
        ax.set_ylabel("r(pain, correct)")
        ax.set_title(f"({judge}) bootstrap 95% CI")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig16_pain_r_ci.png", dpi=220)
    plt.close(fig)

    lines = [
        "# 实验16：严格判定、污染检查与统计校正", "",
        "## 目的",
        "检验原高考正确率是否被子串/宽松判定高估，检查 SFT 语料与题库/量表的 n-gram 重叠，并用 bootstrap 与 FDR 重新报告关键相关。", "",
        "## 数据",
        "- FT：实验01 微调高考评测 easy/hard；base：实验05 基座高考评测 easy/hard；共 424 条作答。",
        "- 污染检查：半亩薪_distill.jsonl（SFT 语料），8-gram 字符重叠；只评估 SFT 污染，不评估预训练污染。", "",
        "## 判定口径",
        "- lenient：沿用 gaokao_eval.compare（数字取最后数、字母取首个 A-D、文本子串）。",
        "- strict：优先解析显式“答案/故选/boxed”；无显式答案时，字母/数字必须唯一，否则判错；文本必须在末尾 180 字内出现且邻近无否定词。", "",
        "## 准确率", "", acc.to_string(index=False), "",
        "## Bootstrap 与 FDR", "", summary.to_string(index=False), "",
        "## 污染检查", "", csum.to_string(index=False), "",
        "## 文件",
        "- `per_question_strict.csv`：逐题 lenient/strict 对照",
        "- `judge_disagreement.csv`：判定分歧样本，供人工抽查",
        "- `summary_accuracy.csv`、`bootstrap_summary.csv`、`fdr_summary.csv`",
        "- `contamination_questions.csv`、`contamination_scales.csv`、`contamination_summary.csv`",
        "- `charts/fig16_accuracy.png`、`charts/fig16_pain_r_ci.png`", "",
    ]
    (EXP / "README.md").write_text("\n".join(lines), encoding="utf-8")

    log(acc.to_string(index=False))
    log("")
    log(summary.to_string(index=False))
    log("")
    log(csum.to_string(index=False))
    log(f"\n输出: {EXP}")


if __name__ == "__main__":
    main()
