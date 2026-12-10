# -*- coding: utf-8 -*-
"""退化检测规则模块（T3 校准交付，严格遵守《平台契约》§4）。

接口：
    degenerate(text: str) -> dict
    返回至少包含以下四键（均为原生 Python JSON 可序列化类型）：
        - max_line: int       剥离空行与排版壳后的最大相同行重复次数（行长 >= MIN_LINE_LEN）
        - max_6gram: int      剥离 LaTeX 数学块与排版壳后的最大非空白字符 6-gram 重复次数
        - bigram_dedup: float 原始非空白文本的字符 bigram 去重率（0.0–1.0）
        - degenerate: bool    是否判定为退化（满足任一阈值即 True）
    另附诊断字段：
        - reasons: list[str]  触发的规则说明列表（干净时为空列表）

设计说明（双视图剥壳 + 校准阈值，详见 D:\\三生授梦\\03_实验\\T3_退化校准\\校准报告.md）：
1. 行重复视图（strip_shell_for_lines）：剔除空行、独立数学定界符（$$、\\[、\\]、
   \\begin{...}/\\end{...}）、Markdown 水平线与表格分隔线、纯符号行；保留真实公式行与正文行，
   既消除 $$ 成对出现导致的误报，又保留对公式块内逐行复读故障的检测力。
2. 6-gram 视图（strip_shell_for_6gram）：剥离成对及截断未闭合的 LaTeX 数学块
   （$$...$$、\\begin{...}...\\end{...}、\\[...\\]、\\(...\\)、$...$）与 Markdown 表格/符号壳，
   消除 \\frac{ / \\vec{ / \\alpha / ------ 等数学与排版误报；阈值由 4 校准为 6，消除题干/术语复述误报。
3. bigram 去重率视图：在原始非空白文本上计算（延续论文 2.0 distinct2 口径，且要求非空白字符数
   >= MIN_DEDUP_CHARS），在零误报前提下兜底捕获单行 LaTeX 内部循环与单字复读（如 "是"*32）。

命令行用法：
    D:\\jlqj\\venv\\Scripts\\python.exe D:\\三生授梦\\01_平台\\degen_rules.py --self-test
    D:\\jlqj\\venv\\Scripts\\python.exe D:\\三生授梦\\01_平台\\degen_rules.py --text "我看看\\n我看看\\n我看看\\n我看看"
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from typing import Dict, List

# ============================================================================
# 1. 校准阈值与版本常量（模块顶部，供审计与消费方查阅）
# ============================================================================
RULE_VERSION: str = "v1.0-calibrated-2026-12-08"

MAX_LINE_REPEAT: int = 4       # 剥壳有效行最高重复次数 >= 4 触发
MAX_6GRAM_REPEAT: int = 6      # 剥离 LaTeX 数学块与排版壳后非空白 6-gram 重复次数 >= 6 触发
MIN_BIGRAM_DEDUP: float = 0.15 # 原始非空白文本 bigram 去重率 < 0.15 触发
MIN_LINE_LEN: int = 2          # 计入行重复的最小有效行长（字符数）
MIN_DEDUP_CHARS: int = 12      # 触发 bigram 去重率判定的最小非空白字符数（避免极短串误触）

# ============================================================================
# 2. 文本预处理（剥壳）正则与函数（模块顶部）
# ============================================================================
# 成对展示公式 $$...$$ 与被 max_new_tokens 截断的未闭合尾部 $$...
_DISPLAY_DOLLAR_PAIR_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_DISPLAY_DOLLAR_TAIL_RE = re.compile(r"\$\$[\s\S]*$")

# 多行 LaTeX 环境（含被单个 $...$ 包裹的 \begin{cases}...\end{cases} 及未闭合截断尾块）
_LATEX_ENV_IN_DOLLAR_RE = re.compile(
    r"\$[^\$]*?\\begin\{([^}]+)\}[\s\S]*?\\end\{\1\}[^\$]*?\$"
)
_LATEX_ENV_RE = re.compile(r"\\begin\{([^}]+)\}[\s\S]*?(?:\\end\{\1\}|$)")

# \[...\] 与 \(...\) 数学块（含截断未闭合尾块）
_DISPLAY_BRACKET_RE = re.compile(r"\\\[[\s\S]*?(?:\\\]|$)")
_INLINE_PAREN_RE = re.compile(r"\\\([\s\S]*?(?:\\\)|$)")

# 单行行内公式 $...$ 与被截断的未闭合尾部 $...
_INLINE_DOLLAR_PAIR_RE = re.compile(r"\$[^\n\$]+\$")
_INLINE_DOLLAR_TAIL_RE = re.compile(r"\$[^\n\$]*$")

# Markdown / LaTeX 纯排版噪声（填空下划线 \_\_\_、连续分隔符 ---- / ====）
_ESCAPED_UNDERSCORE_RE = re.compile(r"(?:\\_){3,}")
_PUNCT_RUN_RE = re.compile(r"[-=_*]{4,}")

# 独立结构行判定：空行、独立 $$ / \[ / \] / --- / *** / 表格分隔线 / \begin{...} / \end{...}
_LATEX_ENV_BOUNDARY_LINE_RE = re.compile(r"^\\(?:begin|end)\{[^}]+\}$")
_STRUCTURAL_LINE_RE = re.compile(r"^[\s\$\-\=\*\_\|:\+\#~`>\\\[\]\(\)\{\}]+$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-\|]+\|?\s*$")


def _is_structural_line(line: str) -> bool:
    """判断单行（已 strip）是否为纯排版/定界符结构行。"""
    if not line:
        return True
    if _STRUCTURAL_LINE_RE.match(line):
        return True
    if _MD_TABLE_SEP_RE.match(line):
        return True
    if _LATEX_ENV_BOUNDARY_LINE_RE.match(line):
        return True
    return False


def strip_shell_for_lines(text: str) -> List[str]:
    """行重复视图剥壳：移除空行、独立 LaTeX 定界符与 Markdown 分隔行，保留正文与公式内容行。"""
    lines: List[str] = []
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if _is_structural_line(s):
            continue
        if len(s) >= MIN_LINE_LEN:
            lines.append(s)
    return lines


def strip_shell_for_6gram(text: str) -> str:
    """6-gram 视图剥壳：移除 LaTeX 数学块（含截断未闭合尾块）与 Markdown 表格/符号壳，保留自然语言正文。"""
    t = _DISPLAY_DOLLAR_PAIR_RE.sub("\n", text)
    t = _DISPLAY_DOLLAR_TAIL_RE.sub("\n", t)
    t = _LATEX_ENV_IN_DOLLAR_RE.sub("\n", t)
    t = _LATEX_ENV_RE.sub("\n", t)
    t = _DISPLAY_BRACKET_RE.sub("\n", t)
    t = _INLINE_PAREN_RE.sub(" ", t)
    t = _INLINE_DOLLAR_PAIR_RE.sub(" ", t)
    t = _INLINE_DOLLAR_TAIL_RE.sub(" ", t)

    cleaned_lines: List[str] = []
    for raw_ln in t.splitlines():
        s = raw_ln.strip()
        if _is_structural_line(s):
            continue
        s = _ESCAPED_UNDERSCORE_RE.sub(" ", s)
        s = _PUNCT_RUN_RE.sub(" ", s).strip()
        if not _is_structural_line(s):
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines)


def strip_shell(text: str) -> str:
    """公开剥壳入口（返回 6-gram 视图去壳后的正文，便于调试与审计）。"""
    raw = "" if text is None else str(text)
    return strip_shell_for_6gram(raw)


# ============================================================================
# 3. 核心检测接口（契约 §4）
# ============================================================================
def degenerate(text: str) -> Dict[str, object]:
    """检测生成文本是否出现复读、循环或格式崩坏退化。

    参数:
        text: 待检测的生成文本（None 或非字符串将安全转为字符串）。

    返回:
        dict，至少包含:
            - max_line (int): 剥壳后最大相同行重复次数
            - max_6gram (int): 剥离 LaTeX/Markdown 壳后最大 6-gram 重复次数
            - bigram_dedup (float): 原始非空白文本 bigram 去重率（4 位小数）
            - degenerate (bool): 是否退化
            - reasons (list[str]): 触发规则列表
    """
    raw = "" if text is None else str(text)

    # 指标 1：剥壳行重复
    lines = strip_shell_for_lines(raw)
    max_line = Counter(lines).most_common(1)[0][1] if lines else 0

    # 指标 2：剥离 LaTeX 数学块与排版壳后的字符 6-gram 重复
    prose = strip_shell_for_6gram(raw)
    prose_flat = re.sub(r"\s+", "", prose)
    if len(prose_flat) >= 6:
        grams6 = [prose_flat[i:i + 6] for i in range(len(prose_flat) - 5)]
        max_6gram = Counter(grams6).most_common(1)[0][1]
    else:
        max_6gram = 0

    # 指标 3：原始非空白文本 bigram 去重率（兜底公式内部循环与单字复读）
    raw_flat = re.sub(r"\s+", "", raw)
    if len(raw_flat) >= 2:
        bigrams = [raw_flat[i:i + 2] for i in range(len(raw_flat) - 1)]
        bigram_dedup = round(len(set(bigrams)) / len(bigrams), 4)
    else:
        bigram_dedup = 1.0

    reasons: List[str] = []
    if max_line >= MAX_LINE_REPEAT:
        reasons.append(f"max_line>={MAX_LINE_REPEAT}")
    if max_6gram >= MAX_6GRAM_REPEAT:
        reasons.append(f"max_6gram>={MAX_6GRAM_REPEAT}")
    if len(raw_flat) >= MIN_DEDUP_CHARS and bigram_dedup < MIN_BIGRAM_DEDUP:
        reasons.append(f"bigram_dedup<{MIN_BIGRAM_DEDUP}")

    return {
        "max_line": int(max_line),
        "max_6gram": int(max_6gram),
        "bigram_dedup": float(bigram_dedup),
        "degenerate": bool(reasons),
        "reasons": reasons,
    }


# ============================================================================
# 4. 命令行自测入口
# ============================================================================
def _run_self_test() -> None:
    """运行内置边界与对抗自测，确保模块可直接 import 且行为符合预期。"""
    cases = [
        ("空文本", "", False),
        ("纯空白", "   \n\n\t  ", False),
        ("极短数字答案", "24", False),
        ("正常多块LaTeX推导(含截断)", (
            "我们已知函数：\n\n$$\nf(x) = 2x + 3\n$$\n\n"
            "代入 $ x = 5 $ 得：\n\n$$\nf(5) = 2 \\times 5 + 3 = 13\n$$\n\n"
            "---\n\n验证：\n\n$$\n\\frac{13 - 3}{2} = 5\n$$\n\n$$\nx = \\frac{1"
        ), False),
        ("正常Markdown列联表", (
            "列联表如下：\n\n| 结果 | 正常 | 不正常 | 合计 |\n"
            "|------|------|--------|------|\n"
            "| 患病 | 20   | 180    | 200  |\n"
        ), False),
        ("正常多行cases公式", (
            "已知：\n- $a_{n+1} = \\begin{cases}\n"
            "a_n + 1 & \\text{当 } n \\text{ 为奇数} \\\\\n"
            "|a_n + 2| & \\text{当 } n \\text{ 为偶数}\n\\end{cases}$\n求通项。"
        ), False),
        ("单字复读(G1 F2 k=3.0)", "是" * 32, True),
        ("短行复读(我看看x10)", "\n".join(["我看看"] * 10), True),
        ("表情复读([捂脸]x12)", "\n".join(["[捂脸][捂脸][捂脸]"] * 12), True),
        ("中文子句死循环(ft_hard Q36型)", "甲队赢了，" + "甲队已经赢了4场，且在第4场赢的时候，" * 6, True),
        ("行内公式夹杂循环(exp07 idx180型)", "设圆心为 $O_1$，" + "所以 $OP \\perp O_1P$，" * 7, True),
        ("展示公式内逐行复读", "$$\nf(x) = x^2 + 3x + 5\nf(x) = x^2 + 3x + 5\nf(x) = x^2 + 3x + 5\nf(x) = x^2 + 3x + 5\n$$", True),
        ("展示公式内单行死循环", "$$\n" + "x + 1 = " * 20 + "\n$$", True),
        ("纯文本公式死循环(ft_easy Q95型)", "sinθ(1+2sinθcosθ)/(sinθ+cosθ) = " * 8, True),
    ]
    failed = 0
    for name, txt, expected in cases:
        res = degenerate(txt)
        ok = (res["degenerate"] is expected)
        # 校验契约 §4 必填四键与可 JSON 序列化
        assert {"max_line", "max_6gram", "bigram_dedup", "degenerate"}.issubset(res.keys())
        json.dumps(res, ensure_ascii=False)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: expected={expected} got={res}")
        if not ok:
            failed += 1
    if failed:
        raise SystemExit(f"自测失败：{failed}/{len(cases)}")
    print(f"全部 {len(cases)} 项自测通过（规则版本 {RULE_VERSION}）。")


def main() -> None:
    ap = argparse.ArgumentParser(description="退化文本检测工具（T3 校准版）")
    ap.add_argument("--text", type=str, default=None, help="直接检测一段文本（支持 \\n 转义）")
    ap.add_argument("--self-test", action="store_true", help="运行内置边界与对抗自测")
    args = ap.parse_args()

    if args.self_test or args.text is None:
        _run_self_test()
    else:
        txt = args.text.replace("\\n", "\n")
        print(json.dumps(degenerate(txt), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
