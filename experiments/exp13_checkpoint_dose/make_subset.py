# -*- coding: utf-8 -*-
"""实验13：生成固定的 48 题分层高考子集（easy 24 + hard 24）。"""
import json
import random
from pathlib import Path

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验13_检查点剂量"
OUT = EXP / "inputs" / "checkpoint_questions_48.jsonl"
EXAMS = {
    "easy": ROOT / "01_原始材料" / "题库" / "简单题" / "gaokao_easy_questions.jsonl",
    "hard": ROOT / "01_原始材料" / "题库" / "难题" / "gaokao_hard_questions.jsonl",
}
N_PER_SPLIT = 24
SEED = 42


def allocate(counts, total):
    """按比例分配 total 个名额，最大余数法。"""
    n = sum(counts.values())
    raw = {k: counts[k] / n * total for k in counts}
    base = {k: int(raw[k]) for k in counts}
    remain = total - sum(base.values())
    order = sorted(counts, key=lambda k: (raw[k] - base[k]), reverse=True)
    for k in order[:remain]:
        base[k] += 1
    return base


def main():
    rng = random.Random(SEED)
    out = []
    for split, path in EXAMS.items():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        groups = {}
        for r in rows:
            groups.setdefault(r.get("answer_type", "unknown"), []).append(r)
        counts = {k: len(v) for k, v in groups.items()}
        alloc = allocate(counts, N_PER_SPLIT)
        print(f"{split}: total={len(rows)} counts={counts} alloc={alloc}")
        for atype, n in alloc.items():
            picked = rng.sample(groups[atype], n)
            for r in picked:
                r = dict(r)
                r["source_dataset"] = split
                out.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
