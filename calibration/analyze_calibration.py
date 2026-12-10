# -*- coding: utf-8 -*-
"""T3 退化规则校准分析脚本（纯 CPU，零模型加载）。

读取只读存量数据：
- 实验01_微调高考评测 (easy 112 + hard 100)
- 实验05_基座高考评测 (easy 112 + hard 100)
- 实验07_多采样PassRate/samples.csv (240 = base 120 + finetuned 120)
- G1_注入预测试/results.json (phaseB 4 题 × 4 档位，含 60 字前缀与旧规则指标)

输出：控制台对比分析（后续脚本可复用本模块产出 metrics.csv）。
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# -------- 数据路径（只读） --------
PATHS = {
    "ft_easy": Path(r"D:\jlqj\03_实验成果\实验01_微调高考评测\easy\per_question_flagged.csv"),
    "ft_hard": Path(r"D:\jlqj\03_实验成果\实验01_微调高考评测\hard\per_question_flagged.csv"),
    "base_easy": Path(r"D:\jlqj\03_实验成果\实验05_基座高考评测\easy\per_question_flagged.csv"),
    "base_hard": Path(r"D:\jlqj\03_实验成果\实验05_基座高考评测\hard\per_question_flagged.csv"),
    "exp07": Path(r"D:\jlqj\03_实验成果\实验07_多采样PassRate\samples.csv"),
    "g1": Path(r"D:\三生授梦\03_实验\G1_注入预测试\results.json"),
}

# -------- 人工逐题核验的真退化金标 --------
# ft_easy 13 题为旧 27 题中的真退化循环；Q158/Q160 为旧规则漏报的截断 3 轮循环
GOLD_FT_EASY_CORE = {16, 56, 60, 79, 80, 95, 113, 150, 159, 184, 186, 203, 209}
GOLD_FT_EASY_EXT = GOLD_FT_EASY_CORE | {158, 160}
# ft_hard 5 题为旧 11 题中的真退化循环
GOLD_FT_HARD_CORE = {36, 40, 85, 104, 108}
# base_easy / base_hard / exp07_base 经逐题核验均为 0 真退化
# exp07_ft (行号) 真退化核心集（11 条）
GOLD_EXP07_FT_CORE = {121, 123, 127, 159, 180, 186, 193, 198, 206, 212, 227}

# -------- 剥壳正则 --------
STRUCTURAL_LINE_RE = re.compile(r"^[\s\$\-\=\*\_\|:\+\#~`>]+$")
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-\|]+\|?\s*$")
DISPLAY_DOLLAR_PAIR_RE = re.compile(r"\$\$[\s\S]*?\$\$")
DISPLAY_DOLLAR_TAIL_RE = re.compile(r"\$\$[\s\S]*$")
LATEX_ENV_IN_DOLLAR_RE = re.compile(r"\$[^\$]*?\\begin\{([^}]+)\}[\s\S]*?\\end\{\1\}[^\$]*?\$")
LATEX_ENV_RE = re.compile(r"\\begin\{([^}]+)\}[\s\S]*?(?:\\end\{\1\}|$)")
DISPLAY_BRACKET_RE = re.compile(r"\\\[[\s\S]*?(?:\\\]|$)")
INLINE_PAREN_RE = re.compile(r"\\\([\s\S]*?(?:\\\)|$)")
INLINE_DOLLAR_PAIR_RE = re.compile(r"\$[^\n\$]+\$")
INLINE_DOLLAR_TAIL_RE = re.compile(r"\$[^\n\$]*$")
ESCAPED_UNDERSCORE_RE = re.compile(r"(?:\\_){3,}")
PUNCT_RUN_RE = re.compile(r"[-=_*]{4,}")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")


def strip_raw(text: str) -> str:
    return str(text)


def strip_delims_only(text: str) -> str:
    """方案 P1：仅剔除空行、$$ / --- / 表格分隔线等纯结构行。"""
    out = []
    for ln in str(text).splitlines():
        s = ln.strip()
        if not s:
            continue
        if STRUCTURAL_LINE_RE.match(s) or MD_TABLE_SEP_RE.match(s):
            continue
        s = ESCAPED_UNDERSCORE_RE.sub(" ", s)
        s = PUNCT_RUN_RE.sub(" ", s).strip()
        if s and not STRUCTURAL_LINE_RE.match(s):
            out.append(s)
    return "\n".join(out)


def strip_latex_blocks(text: str) -> str:
    """方案 P2+：剥离 LaTeX 数学块（$$...$$、\\begin{...}...\\end{...}、\\[...\\]、\\(...\\)、$...$，
    均含截断未闭合尾块）及 Markdown 分隔线/表格线/纯符号行/空行。"""
    t = str(text)
    t = DISPLAY_DOLLAR_PAIR_RE.sub("\n", t)
    t = DISPLAY_DOLLAR_TAIL_RE.sub("\n", t)
    t = LATEX_ENV_IN_DOLLAR_RE.sub("\n", t)
    t = LATEX_ENV_RE.sub("\n", t)
    t = DISPLAY_BRACKET_RE.sub("\n", t)
    t = INLINE_PAREN_RE.sub(" ", t)
    t = INLINE_DOLLAR_PAIR_RE.sub(" ", t)
    t = INLINE_DOLLAR_TAIL_RE.sub(" ", t)
    out = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s:
            continue
        if STRUCTURAL_LINE_RE.match(s) or MD_TABLE_SEP_RE.match(s):
            continue
        s = ESCAPED_UNDERSCORE_RE.sub(" ", s)
        s = PUNCT_RUN_RE.sub(" ", s).strip()
        if s and not STRUCTURAL_LINE_RE.match(s):
            out.append(s)
    return "\n".join(out)


def strip_latex_blocks_placeholder(text: str) -> str:
    """方案 P3：与 P2 相同，但用不可重复短标记替代行内公式？不对，直接测试把行内数学替换为空格 vs 占位。
    这里测试把纯 Markdown 标题/加粗壳也剥掉。"""
    t = strip_latex_blocks(text)
    out = []
    for ln in t.splitlines():
        s = re.sub(r"^#{1,6}\s*", "", ln)
        s = s.replace("**", "").strip()
        if s and not STRUCTURAL_LINE_RE.match(s):
            out.append(s)
    return "\n".join(out)


def strip_latex_cmds(text: str) -> str:
    """方案 P4：保留公式内容，仅剥除 \\frac 等 LaTeX 控制词与分隔符。"""
    t = str(text)
    t = ESCAPED_UNDERSCORE_RE.sub(" ", t)
    t = LATEX_CMD_RE.sub("", t)
    t = t.replace("$$", "\n").replace("$", " ")
    out = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s:
            continue
        if STRUCTURAL_LINE_RE.match(s) or MD_TABLE_SEP_RE.match(s):
            continue
        s = PUNCT_RUN_RE.sub(" ", s).strip()
        if s and not STRUCTURAL_LINE_RE.match(s):
            out.append(s)
    return "\n".join(out)


def eval_text(text: str, strip_fn, d2_on_raw: bool = True, min_line_len: int = 2,
              non_overlap_6gram: bool = False):
    cleaned = strip_fn(text)
    lines = [ln.strip() for ln in cleaned.splitlines() if len(ln.strip()) >= min_line_len]
    lc = Counter(lines)
    max_line = lc.most_common(1)[0][1] if lc else 0
    top_line = lc.most_common(1)[0][0] if lc else ""

    flat = re.sub(r"\s+", "", cleaned)
    if non_overlap_6gram:
        # 计算不重叠出现次数（防重叠计数偏高，但计算略慢；这里对 top 候选做精确 count）
        grams6 = [flat[i:i + 6] for i in range(max(0, len(flat) - 5))]
        if grams6:
            # 用 str.count 计算不重叠出现次数
            seen = set(grams6)
            best_g, max_6gram = "", 0
            for g in seen:
                c = flat.count(g)
                if c > max_6gram:
                    max_6gram, best_g = c, g
            top_6g = best_g
        else:
            max_6gram, top_6g = 0, ""
    else:
        grams6 = [flat[i:i + 6] for i in range(max(0, len(flat) - 5))]
        gc = Counter(grams6)
        max_6gram = gc.most_common(1)[0][1] if gc else 0
        top_6g = gc.most_common(1)[0][0] if gc else ""

    d2_src = re.sub(r"\s+", "", str(text)) if d2_on_raw else flat
    bigrams = [d2_src[i:i + 2] for i in range(max(0, len(d2_src) - 1))]
    dedup = len(set(bigrams)) / len(bigrams) if bigrams else 1.0
    return {
        "max_line": max_line,
        "max_6gram": max_6gram,
        "bigram_dedup": round(dedup, 4),
        "top_line": top_line,
        "top_6gram": top_6g,
        "clean_len": len(flat),
    }


def main():
    dfs = {
        "base_E": pd.read_csv(PATHS["base_easy"]),
        "base_H": pd.read_csv(PATHS["base_hard"]),
        "ft_E": pd.read_csv(PATHS["ft_easy"]),
        "ft_H": pd.read_csv(PATHS["ft_hard"]),
    }
    exp07 = pd.read_csv(PATHS["exp07"])
    dfs["e07_B"] = exp07[exp07["model"] == "base"].copy()
    dfs["e07_F"] = exp07[exp07["model"] == "finetuned"].copy()

    schemes = [
        ("P0_raw(旧2.0)", strip_raw, True, False),
        ("P1_仅剥分隔行", strip_delims_only, True, False),
        ("P2_剥LaTeX块(d2_raw)", strip_latex_blocks, True, False),
        ("P2_剥LaTeX块(d2_clean)", strip_latex_blocks, False, False),
        ("P2_剥LaTeX块(不重叠6g,d2_raw)", strip_latex_blocks, True, True),
        ("P3_剥LaTeX块+MD壳(d2_raw)", strip_latex_blocks_placeholder, True, False),
        ("P4_仅剥LaTeX命令(d2_raw)", strip_latex_cmds, True, False),
    ]

    thresholds = [
        (4, 4, 0.15),
        (4, 5, 0.15),
        (4, 6, 0.15),
        (4, 6, 0.20),
        (4, 5, 0.25),
        (4, 6, 0.25),
    ]

    for sname, sfn, d2_raw, non_ov in schemes:
        print(f"\n==================== {sname} ====================")
        cache = {}
        for dname, df in dfs.items():
            cache[dname] = [eval_text(t, sfn, d2_on_raw=d2_raw, non_overlap_6gram=non_ov)
                            for t in df["answer_text"].fillna("")]
        for th_l, th_g, th_d in thresholds:
            cnt = {}
            for dname, df in dfs.items():
                flags = [(m["max_line"] >= th_l) or (m["max_6gram"] >= th_g) or (m["bigram_dedup"] < th_d)
                         for m in cache[dname]]
                cnt[dname] = sum(flags)
                if dname == "ft_E":
                    hit = set(df.loc[flags, "question_id"].astype(int))
                    tp_e = len(hit & GOLD_FT_EASY_CORE)
                    ext_e = sorted(hit & (GOLD_FT_EASY_EXT - GOLD_FT_EASY_CORE))
                    fp_e = sorted(hit - GOLD_FT_EASY_EXT)
                elif dname == "ft_H":
                    hit = set(df.loc[flags, "question_id"].astype(int))
                    tp_h = len(hit & GOLD_FT_HARD_CORE)
                    fp_h = sorted(hit - GOLD_FT_HARD_CORE)
                elif dname == "e07_F":
                    hit = set(df.index[flags])
                    tp_07 = len(hit & GOLD_EXP07_FT_CORE)
                    miss_07 = sorted(GOLD_EXP07_FT_CORE - hit)
                    fp_07 = sorted(hit - GOLD_EXP07_FT_CORE)
            print(
                f"  th=({th_l},{th_g},{th_d:.2f}) | "
                f"B_E={cnt['base_E']:>2} B_H={cnt['base_H']:>2} e07B={cnt['e07_B']:>2} | "
                f"F_E={cnt['ft_E']:>2}(TP={tp_e}/13 ext={ext_e} FP={fp_e}) | "
                f"F_H={cnt['ft_H']:>2}(TP={tp_h}/5 FP={fp_h}) | "
                f"e07F={cnt['e07_F']:>2}(TP={tp_07}/11 miss={miss_07} extra={fp_07})"
            )

    # 重点诊断 P2 在 idx=180 及 base_H Q97、ft_E Q3/Q25、ft_E Q158/Q160 上的细节
    print("\n==================== P2 关键边界例明细 ====================")
    for label, text in [
        ("e07_F idx=180 (所以 $OP⊥O1P$ 循环)", exp07.iloc[180]["answer_text"]),
        ("e07_F idx=212 (这道题应该不难×4)", exp07.iloc[212]["answer_text"]),
        ("e07_F idx=123 (我感觉这个题目...)", exp07.iloc[123]["answer_text"]),
        ("e07_F idx=194 (cos2A+cos2B 正常推导)", exp07.iloc[194]["answer_text"]),
        ("e07_F idx=234 ((n-1)d 正常推导)", exp07.iloc[234]["answer_text"]),
        ("base_H Q97 (次取出的球的×4)", dfs["base_H"].loc[dfs["base_H"]["question_id"] == 97, "answer_text"].iloc[0]),
        ("ft_E Q3 (log₂0.×5)", dfs["ft_E"].loc[dfs["ft_E"]["question_id"] == 3, "answer_text"].iloc[0]),
        ("ft_E Q160 (圆锥体积×3 截断)", dfs["ft_E"].loc[dfs["ft_E"]["question_id"] == 160, "answer_text"].iloc[0]),
        ("ft_E Q158 (知乎链接×3 截断)", dfs["ft_E"].loc[dfs["ft_E"]["question_id"] == 158, "answer_text"].iloc[0]),
        ("ft_H Q36 (赢了4场×6)", dfs["ft_H"].loc[dfs["ft_H"]["question_id"] == 36, "answer_text"].iloc[0]),
    ]:
        m_ov = eval_text(text, strip_latex_blocks, d2_on_raw=True, non_overlap_6gram=False)
        m_no = eval_text(text, strip_latex_blocks, d2_on_raw=True, non_overlap_6gram=True)
        print(f"  {label}:")
        print(f"    overlap  : ml={m_ov['max_line']}({m_ov['top_line'][:16]!r}) 6g={m_ov['max_6gram']}({m_ov['top_6gram']!r}) d2={m_ov['bigram_dedup']}")
        print(f"    non-ovlp : ml={m_no['max_line']} 6g={m_no['max_6gram']}({m_no['top_6gram']!r}) d2={m_no['bigram_dedup']}")

    # -------- 样本外验证：实验 13（检查点剂量）与实验 14（Adapter 强度） --------
    print("\n==================== 样本外验证：实验13 检查点剂量 (48 题) ====================")
    for ckpt in ["ckpt-0", "ckpt-100", "ckpt-200", "ckpt-300", "ckpt-400", "ckpt-500", "ckpt-555"]:
        p = Path(rf"D:\jlqj\03_实验成果\实验13_检查点剂量\gaokao_48\{ckpt}\per_question_flagged.csv")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        old_n = int(df["degenerate"].sum())
        ms = [eval_text(t, strip_latex_blocks, d2_on_raw=True) for t in df["answer_text"].fillna("")]
        n4 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 4 or m["bigram_dedup"] < 0.15)
        n5 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 5 or m["bigram_dedup"] < 0.15)
        n6 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 6 or m["bigram_dedup"] < 0.15)
        print(f"  {ckpt:>8}: old={old_n:>2}/48 | P2+(4,4)={n4:>2} | P2+(4,5)={n5:>2} | P2+(4,6)={n6:>2}")

    print("\n==================== 样本外验证：实验14 Adapter 强度 (48 题) ====================")
    for sc in ["scale-0.00", "scale-0.25", "scale-0.50", "scale-0.75", "scale-0.85", "scale-0.90", "scale-0.95", "scale-1.00"]:
        p = Path(rf"D:\jlqj\03_实验成果\实验14_Adapter强度\gaokao_48\{sc}\per_question_flagged.csv")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        old_n = int(df["degenerate"].sum())
        ms = [eval_text(t, strip_latex_blocks, d2_on_raw=True) for t in df["answer_text"].fillna("")]
        n4 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 4 or m["bigram_dedup"] < 0.15)
        n5 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 5 or m["bigram_dedup"] < 0.15)
        n6 = sum(1 for m in ms if m["max_line"] >= 4 or m["max_6gram"] >= 6 or m["bigram_dedup"] < 0.15)
        print(f"  {sc:>10}: old={old_n:>2}/48 | P2+(4,4)={n4:>2} | P2+(4,5)={n5:>2} | P2+(4,6)={n6:>2}")

    # -------- 负控验证：G1 phaseB (60 字前缀) + phaseA k=3.0 正控 --------
    print("\n==================== G1 负控 / 正控检查 ====================")
    g1 = json.loads(PATHS["g1"].read_text(encoding="utf-8"))
    for rec in g1["phaseB_F1_loop"]:
        a = rec["alpha_rel"]
        print(f"  phaseB alpha_rel={a} (old degen_rate={rec['degen_rate']}):")
        for i, g in enumerate(rec["gens"], 1):
            m = eval_text(g["head"], strip_latex_blocks, d2_on_raw=True)
            f4 = m["max_line"] >= 4 or m["max_6gram"] >= 4 or m["bigram_dedup"] < 0.15
            f6 = m["max_line"] >= 4 or m["max_6gram"] >= 6 or m["bigram_dedup"] < 0.15
            print(f"    P{i} (full_len={g['len']}, old=({g['max_line']},{g['max_6gram']},{g['bigram_dedup']},{g['degenerate']})) "
                  f"head_P2+=({m['max_line']},{m['max_6gram']},{m['bigram_dedup']}) flag4={f4} flag6={f6}")
    # phaseA k=3.0 WAIS loop check
    print("  phaseA k=3.0 WAIS answers_head:")
    for i, w in enumerate(g1["phaseA_F2_bias"][-1]["wais_answers_head"], 1):
        m = eval_text(w, strip_latex_blocks, d2_on_raw=True)
        f6 = m["max_line"] >= 4 or m["max_6gram"] >= 6 or m["bigram_dedup"] < 0.15
        print(f"    WAIS#{i} ({w[:20]!r}): P2+=({m['max_line']},{m['max_6gram']},{m['bigram_dedup']}) flag6={f6}")


if __name__ == "__main__":
    main()
