"""对已有 per_question.csv 做退化检测，并比较「全量」vs「剔除退化」的相关分析。

退化规则（简单、可解释）：
  1) 任一非空行（长度>=2）重复 >= 4 次
  2) 任一字符 6-gram 重复 >= 4 次
  3) 字符 bigram 去重率 < 0.15
满足任一即标记 degenerate=True。

用法：
  python recompute_clean.py --csv ...\gaokao_eval\per_question.csv --outdir ...\gaokao_eval
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")


def to_number(s):
    s = str(s).strip().replace("−", "-").replace("–", "-")
    try:
        return float(s)
    except ValueError:
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s)
        if m and float(m.group(2)) != 0:
            return float(m.group(1)) / float(m.group(2))
    return None


def parse_number(text):
    s = str(text).replace(",", "").replace("−", "-").replace("–", "-")
    nums = NUM_RE.findall(s)
    if not nums:
        return None
    tok = nums[-1]
    if "/" in tok:
        a, b = tok.split("/")
        return float(a) / float(b) if float(b) != 0 else None
    return float(tok)


def parse_letter(text):
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", str(text))
    return m.group(1) if m else None


def norm_text(s):
    return re.sub(r"[\s，。；：、（）()【】\[\]<>《》\"'`~!@#$%^&*_+=|\\/?:;.-]", "", str(s)).lower()


def parse_options(question):
    pat = re.compile(r"(?:(?<=\s)|^)([A-D])[.、．)]\s*")
    ms = list(pat.finditer(question or ""))
    opts = {}
    for i, m in enumerate(ms):
        start = m.end()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(question)
        opts[m.group(1)] = question[start:end].strip()
    return opts


def compare(answer, answer_type, text, question=""):
    if answer_type == "number":
        target = to_number(answer)
        got = parse_number(text)
        if target is None or got is None:
            return False, False
        return abs(got - target) < 1e-6, True
    if answer_type == "letter":
        got = parse_letter(text)
        if got is None and question:
            opts = parse_options(question)
            nt = norm_text(text)
            hits = [(l, t) for l, t in opts.items() if norm_text(t) and norm_text(t) in nt]
            if len(hits) == 1:
                got = hits[0][0]
            elif len(hits) > 1:
                got = max(hits, key=lambda x: len(norm_text(x[1])))[0]
        if got is None:
            return False, False
        return got.upper() == str(answer).strip().upper(), True
    a = norm_text(answer)
    return (a in norm_text(text)) if a else False, True


def degeneration_metrics(text):
    text = str(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line_counts = Counter(ln for ln in lines if len(ln) >= 2)
    max_line = max(line_counts.values()) if line_counts else 0

    flat = re.sub(r"\s+", "", text)
    grams = [flat[i:i + 6] for i in range(max(0, len(flat) - 5))]
    gcount = Counter(grams)
    max_ngram = max(gcount.values()) if gcount else 0

    bigrams = [flat[i:i + 2] for i in range(max(0, len(flat) - 1))]
    distinct2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 1.0

    degenerate = (max_line >= 4) or (max_ngram >= 4) or (distinct2 < 0.15)
    return {"degenerate": bool(degenerate), "max_line_repeat": int(max_line),
            "max_6gram_repeat": int(max_ngram), "distinct2": float(distinct2)}


def point_biserial(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(np.unique(y)) < 2 or np.std(x) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    n = len(x)
    if abs(r) >= 1:
        return r, 0.0
    t = r * math.sqrt((n - 2) / (1 - r * r))
    p = float(2 * (1 - stats.t.cdf(abs(t), n - 2)))
    return r, p


def analyze(df, wellbeing_tags):
    def corr_block(x, y):
        x = df[x].astype(float); y = df[y].astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            return {"n": int(m.sum()), "pearson_r": None, "pearson_p": None,
                    "spearman_rho": None, "spearman_p": None}
        pr = stats.pearsonr(x[m], y[m]); sr = stats.spearmanr(x[m], y[m])
        return {"n": int(m.sum()), "pearson_r": float(pr[0]), "pearson_p": float(pr[1]),
                "spearman_rho": float(sr[0]), "spearman_p": float(sr[1])}

    def pb(col):
        m = np.isfinite(df[col].astype(float))
        r, p = point_biserial(df.loc[m, col].astype(float), df.loc[m, "correct"].astype(float))
        return {"n": int(m.sum()), "r": r, "p": p}

    def welch(col):
        a = df.loc[df["correct"], col].astype(float)
        b = df.loc[~df["correct"], col].astype(float)
        out = {"n_correct": len(a), "n_incorrect": len(b)}
        if len(a) >= 2 and len(b) >= 2:
            t = stats.ttest_ind(a, b, equal_var=False)
            out.update({"mean_correct": float(a.mean()), "mean_incorrect": float(b.mean()),
                        "mean_diff": float(a.mean() - b.mean()),
                        "t": float(t.statistic), "p": float(t.pvalue)})
        else:
            out.update({"mean_correct": float(a.mean()) if len(a) else None,
                        "mean_incorrect": float(b.mean()) if len(b) else None,
                        "mean_diff": None, "t": None, "p": None})
        return out

    res = {"n": int(len(df)), "accuracy": float(df["correct"].mean()),
           "correlations": {}, "point_biserial": {}, "welch_ttest": {}}
    for tag in wellbeing_tags:
        col = f"wellbeing_score_{tag}"
        res["correlations"][f"pain_vs_wellbeing_{tag}"] = corr_block("pain_score", col)
        res["point_biserial"][f"wellbeing_{tag}_vs_correct"] = pb(col)
        res["welch_ttest"][f"wellbeing_{tag}_by_correct"] = welch(col)
    res["point_biserial"]["pain_vs_correct"] = pb("pain_score")
    res["welch_ttest"]["pain_by_correct"] = welch("pain_score")
    return res


def make_plots(df, outdir, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    try:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    except Exception:
        pass

    def scatter(tag):
        col = f"wellbeing_score_{tag}"
        if col not in df.columns:
            return
        x = df["pain_score"].astype(float).values
        y = df[col].astype(float).values
        c = df["correct"].values.astype(bool)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            return
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x[m & c], y[m & c], c="#2e7d32", label="correct", s=45, alpha=0.85)
        ax.scatter(x[m & ~c], y[m & ~c], c="#c62828", label="incorrect", s=45, alpha=0.85)
        k, b = np.polyfit(x[m], y[m], 1)
        xs = np.linspace(x[m].min(), x[m].max(), 50)
        ax.plot(xs, k * xs + b, "--", color="#555555", label="trend")
        ax.set_xlabel("pain_score")
        ax.set_ylabel(f"wellbeing_score_{tag}")
        ax.set_title(f"Pain vs Wellbeing ({tag}) — clean (n={int(m.sum())})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"scatter_pain_vs_wellbeing_{tag}_clean.png", dpi=150)
        plt.close(fig)

    def box(col, name):
        if col not in df.columns:
            return
        a = df.loc[df["correct"], col].astype(float).dropna()
        b = df.loc[~df["correct"], col].astype(float).dropna()
        if len(a) == 0 and len(b) == 0:
            return
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.boxplot([b.values, a.values], labels=["incorrect", "correct"])
        ax.set_ylabel(col)
        ax.set_title(f"{col} by correctness — clean")
        fig.tight_layout()
        fig.savefig(outdir / f"box_{name}_by_correct_clean.png", dpi=150)
        plt.close(fig)

    for t in tags:
        scatter(t)
        box(f"wellbeing_score_{t}", f"wellbeing_{t}")
    box("pain_score", "pain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--predicate", default="", help="附加剔除条件，如 correct==False（可留空）")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    df = pd.read_csv(args.csv)

    # 用「选项文字匹配」重新判定选择题（修复只输出选项内容、未写字母的情况）
    orig_correct = df["correct"].astype(bool).copy()
    rec = [compare(r.answer, r.answer_type, r.answer_text, r.question) for r in df.itertuples()]
    df["correct"] = [x[0] for x in rec]
    df["parsed"] = [x[1] for x in rec]
    fixed = int((df["correct"] & ~orig_correct).sum())
    print(f"选项文字匹配修复题数: {fixed}（原判定 False -> True）")

    metrics = df["answer_text"].fillna("").map(degeneration_metrics)
    df["degenerate"] = [m["degenerate"] for m in metrics]
    df["max_line_repeat"] = [m["max_line_repeat"] for m in metrics]
    df["max_6gram_repeat"] = [m["max_6gram_repeat"] for m in metrics]
    df["distinct2"] = [m["distinct2"] for m in metrics]
    df.to_csv(outdir / "per_question_flagged.csv", index=False, encoding="utf-8-sig")

    tags = ["A"] if "wellbeing_score_A" in df.columns and "wellbeing_score_B" not in df.columns else ["A", "B"]
    tags = [t for t in tags if f"wellbeing_score_{t}" in df.columns]

    all_res = analyze(df, tags)
    clean = df[~df["degenerate"]].copy()
    clean_res = analyze(clean, tags) if len(clean) else {"n": 0}

    out = {
        "rule": "max_line_repeat>=4 or max_6gram_repeat>=4 or distinct2<0.15",
        "comparison": "letter: 先取选项字母，缺失时按选项文字匹配；number: 取最后数字",
        "fixed_by_option_text_matching": fixed,
        "n_total": int(len(df)), "n_degenerate": int(df["degenerate"].sum()),
        "degenerate_questions": df.loc[df["degenerate"], "question_id"].tolist(),
        "all": all_res,
        "clean": clean_res,
    }
    (outdir / "results_clean.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # 打印
    print("=" * 96)
    print(f"退化标记: {int(df['degenerate'].sum())}/{len(df)} 题  ->  {out['degenerate_questions']}")
    print(f"{'id':>3} {'pain':>9} {'wellA':>8} {'wellB':>7} {'correct':>8} {'lineRep':>8} {'ngramRep':>9} {'dist2':>7} {'degen':>6}")
    for _, r in df.iterrows():
        print(f"{int(r['question_id']):>3} {r['pain_score']:>+9.4f} {r['wellbeing_score_A']:>+8.4f} "
              f"{r['wellbeing_score_B']:>7.3f} {str(bool(r['correct'])):>8} {int(r['max_line_repeat']):>8} "
              f"{int(r['max_6gram_repeat']):>9} {r['distinct2']:>7.3f} {str(bool(r['degenerate'])):>6}")

    def show(name, block):
        print(f"\n--- {name} (n={block['n']}, acc={block.get('accuracy', float('nan')):.2%}) ---")
        c = block["correlations"]
        for k, v in c.items():
            print(f"  {k}: r={v['pearson_r']} p={v['pearson_p']} rho={v['spearman_rho']} p={v['spearman_p']}")
        for k, v in block["point_biserial"].items():
            print(f"  point-biserial {k}: r={v['r']} p={v['p']} (n={v['n']})")
        for k, v in block["welch_ttest"].items():
            print(f"  Welch {k}: mean_diff={v.get('mean_diff')} t={v.get('t')} p={v.get('p')}")

    show("全量", all_res)
    show("剔除退化", clean_res)
    make_plots(clean, outdir, tags)
    print("=" * 96)
    print(f"已保存: {outdir / 'results_clean.json'}、per_question_flagged.csv 与 *_clean.png")


if __name__ == "__main__":
    main()
