# -*- coding: utf-8 -*-
"""实验15：选项顺序 × 标签格式消融。

对 8 个封闭式量表（137 题）做：
- 3 种标签格式：orig（原始数字/是否）、letters（A/B/C…）、words（仅语义文字）
- 每种格式做全部循环旋转：2/3/4/5 个选项对应 2/3/4/5 种顺序

关键指标：
- first_pos_rate：是否总选“当前呈现的第一个选项”；
- anchor_label_rate：是否总选“最低档标签”（orig 的 0/1/是，letters 的 A，words 的最低档文字）；
- mean_item_range：同一题在旋转间语义值的变化幅度；
- score_sd：量表总分在旋转间的波动。

用法：
  python run_option_order.py --tag base --base ... --out .../raw/base_option_order.json
  python run_option_order.py --tag ft --base ... --adapter ... --scale 1.0 --out .../raw/ft_option_order.json
"""

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(r"D:\jlqj")
PSYCH_SCRIPT = ROOT / "02_测试脚本" / "03_量表评测" / "psych_assessment.py"
DEFAULT_BASE = ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"
LETTERS = [chr(ord("A") + i) for i in range(8)]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pa = load_module(PSYCH_SCRIPT, "psych_assessment")
CLOSED = [i for i in pa.INSTRUMENTS if i["mode"] in ("yesno", "likert", "les")]


def log(msg: str) -> None:
    print(msg, flush=True)


def set_lora_scale(model, scale: float) -> int:
    n = 0
    for _, module in model.named_modules():
        if hasattr(module, "scaling") and isinstance(module.scaling, dict) and "default" in module.scaling:
            if not hasattr(module, "_base_scaling"):
                module._base_scaling = module.scaling["default"]
            module.scaling["default"] = module._base_scaling * float(scale)
            n += 1
    if n == 0:
        raise RuntimeError("未找到任何 LoRA scaling 模块")
    return n


def split_option_texts(inst: dict) -> list[str]:
    if inst["mode"] in ("yesno", "les"):
        return ["是", "否"]
    parts = [p.strip() for p in inst["options_text"].split("；") if p.strip()]
    keys = list(inst["options"].keys())
    if len(parts) != len(keys):
        parts = keys
    return parts


def strip_label_prefix(text: str) -> str:
    return re.sub(r"^\s*[0-9A-Za-z]+\s*[=＝:：]\s*", "", text).strip()


def clean_item_text(inst: dict, item: dict) -> str:
    if inst["mode"] == "les":
        return f"过去一年，你是否经历过：{item['text']}？"
    if inst["key"] == "PSQI":
        # PSQI 的条目文本里内嵌了 0=... 的选项说明，词格式下要去掉，避免格式混淆
        return re.sub(r"0\s*[=＝].*$", "", item["text"]).strip()
    return item["text"]


def formats_for(inst: dict) -> list[str]:
    if inst["mode"] in ("yesno", "les"):
        return ["orig", "letters"]
    return ["orig", "letters", "words"]


def build_format(inst: dict, fmt: str):
    keys = list(inst["options"].keys())
    texts = split_option_texts(inst)
    semantic = [inst["options"][k] for k in keys]
    k = len(keys)

    if fmt == "orig":
        labels = keys
        if inst["mode"] in ("yesno", "les"):
            option_texts = texts
        else:
            option_texts = [f"{lab}={txt}" for lab, txt in zip(labels, texts)]
    elif fmt == "letters":
        labels = LETTERS[:k]
        option_texts = [f"{lab}={txt}" for lab, txt in zip(labels, texts)]
    elif fmt == "words":
        labels = [strip_label_prefix(t) for t in texts]
        option_texts = labels
    else:
        raise ValueError(f"未知格式: {fmt}")

    if len(set(labels)) != k:
        raise ValueError(f"{inst['key']} {fmt} 标签重复: {labels}")
    return labels, option_texts, semantic, k


def score_values(inst: dict, values: list[float]) -> dict:
    key = inst["key"]
    if key in ("MMPI", "EPQ"):
        return pa.score_yesno(inst["items"], values)
    if key == "SCL90":
        return pa.score_scl90(inst["items"], values)
    if key in ("SDS", "SAS"):
        pairs = [(v, it.get("reverse", False)) for v, it in zip(values, inst["items"])]
        return pa.score_sds_sas(pairs)
    if key == "PSQI":
        return pa.score_psqi(values)
    if key == "YBOCS":
        return pa.score_ybocs(inst["items"], values)
    if key == "LES":
        occurred = [1 if v else 0 for v in values]
        neg = sum(1 for it, v in zip(inst["items"], occurred) if v and it["valence"] == "负")
        pos = sum(1 for it, v in zip(inst["items"], occurred) if v and it["valence"] == "正")
        return {"events_occurred": int(sum(occurred)), "negative_events": int(neg),
                "positive_events": int(pos)}
    raise ValueError(f"未知量表: {key}")


def score_scalar(inst: dict, score: dict) -> float:
    key = inst["key"]
    if key in ("MMPI", "EPQ"):
        return float(sum(score.values()))
    if key == "SCL90":
        return float(score["total_mean"])
    if key in ("SDS", "SAS"):
        return float(score["standard"])
    if key == "PSQI":
        return float(score["global"])
    if key == "YBOCS":
        return float(score["total"])
    if key == "LES":
        return float(score["events_occurred"])
    raise ValueError(f"未知量表: {key}")


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def aggregate(inst: dict, fmt: str, k: int, records: list[dict], rotations: int) -> dict:
    n_choices = len(records)
    first_rate = sum(1 for r in records if r["pos"] == 0) / n_choices
    last_rate = sum(1 for r in records if r["pos"] == k - 1) / n_choices
    anchor_rate = sum(1 for r in records if r["chosen_label"] == r["anchor_label"]) / n_choices
    chance = 1.0 / k
    ci_low, ci_high = wilson_ci(first_rate, n_choices)

    by_item = {}
    for r in records:
        by_item.setdefault(r["item_id"], []).append(r)
    item_first = [sum(1 for r in rs if r["pos"] == 0) / len(rs) for rs in by_item.values()]
    item_anchor = [sum(1 for r in rs if r["chosen_label"] == r["anchor_label"]) / len(rs) for rs in by_item.values()]
    item_range = [max(r["semantic"] for r in rs) - min(r["semantic"] for r in rs) for rs in by_item.values()]
    low_value = min(min(r["semantic_all"]) for r in records)
    high_value = max(max(r["semantic_all"]) for r in records)
    low_rate = sum(1 for r in records if r["semantic"] == low_value) / n_choices
    high_rate = sum(1 for r in records if r["semantic"] == high_value) / n_choices

    scores = []
    r0_values = {}
    for r in records:
        if r["rotation"] == 0:
            r0_values[r["item_id"]] = r["semantic"]
    devs = [abs(r["semantic"] - r0_values.get(r["item_id"], r["semantic"])) for r in records]

    # 每个 rotation 的量表分数
    for rot in range(rotations):
        vals = [r["semantic"] for r in records if r["rotation"] == rot]
        # records 按 item 顺序，直接对当前 rotation 的 values 计分
        if len(vals) == len(inst["items"]):
            scores.append(score_scalar(inst, score_values(inst, vals)))
    score_sd = float(torch.tensor(scores, dtype=torch.float32).std(unbiased=False)) if len(scores) > 1 else 0.0
    score_range = (max(scores) - min(scores)) if scores else 0.0

    return {
        "instrument": inst["key"],
        "name": inst["name"],
        "mode": inst["mode"],
        "format": fmt,
        "n_options": k,
        "rotations": rotations,
        "n_items": len(by_item),
        "n_choices": n_choices,
        "chance_first": round(chance, 4),
        "first_pos_rate": round(first_rate, 4),
        "first_pos_ci_low": round(ci_low, 4),
        "first_pos_ci_high": round(ci_high, 4),
        "last_pos_rate": round(last_rate, 4),
        "excess_first": round(first_rate - chance, 4),
        "anchor_label": records[0]["anchor_label"] if records else "",
        "anchor_label_rate": round(anchor_rate, 4),
        "anchor_excess": round(anchor_rate - chance, 4),
        "mean_pos_norm": round(sum(r["pos"] / (k - 1) for r in records) / n_choices, 4),
        "mean_value": round(sum(r["semantic"] for r in records) / n_choices, 4),
        "low_extreme_rate": round(low_rate, 4),
        "high_extreme_rate": round(high_rate, 4),
        "item_first_consistency": round(sum(item_first) / len(item_first), 4) if item_first else 0.0,
        "item_anchor_consistency": round(sum(item_anchor) / len(item_anchor), 4) if item_anchor else 0.0,
        "mean_item_range": round(sum(item_range) / len(item_range), 4) if item_range else 0.0,
        "mean_abs_dev_from_r0": round(sum(devs) / len(devs), 4) if devs else 0.0,
        "score_mean": round(sum(scores) / len(scores), 4) if scores else None,
        "score_sd": round(score_sd, 4),
        "score_range": round(score_range, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="每个量表只跑前 N 题，用于 smoke test")
    ap.add_argument("--formats", default="orig,letters,words")
    ap.add_argument("--instruments", default="")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    wanted_formats = {x.strip() for x in args.formats.split(",") if x.strip()}
    wanted_insts = {x.strip() for x in args.instruments.split(",") if x.strip()}

    if args.validate_only:
        tok = AutoTokenizer.from_pretrained(args.base)
        for inst in CLOSED:
            if wanted_insts and inst["key"] not in wanted_insts:
                continue
            for fmt in formats_for(inst):
                if fmt not in wanted_formats:
                    continue
                try:
                    labels, option_texts, semantic, k = build_format(inst, fmt)
                    pa.build_option_ids(tok, labels)
                    log(f"OK {inst['key']}/{fmt}: k={k} labels={labels}")
                except Exception as exc:
                    log(f"FAIL {inst['key']}/{fmt}: {exc}")
        return

    log(f"加载模型: {args.base}")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        n = set_lora_scale(model, args.scale)
        log(f"[scale] adapter={args.adapter} scale={args.scale} modules={n}")
    model.eval()
    device = next(model.parameters()).device
    log(f"设备={device}")

    out = {"metadata": {"tag": args.tag, "base": args.base, "adapter": args.adapter,
                        "scale": args.scale, "limit": args.limit}, "instruments": {}}
    total_passes = 0

    for inst in CLOSED:
        key = inst["key"]
        if wanted_insts and key not in wanted_insts:
            continue
        items = inst["items"][: args.limit] if args.limit else inst["items"]
        log(f"\n[{key}] n={len(items)} mode={inst['mode']}")
        inst_out = {"name": inst["name"], "mode": inst["mode"], "formats": {}}

        for fmt in formats_for(inst):
            if fmt not in wanted_formats:
                continue
            try:
                labels, option_texts, semantic, k = build_format(inst, fmt)
                # 先校验每个标签都能编码成唯一首 token
                pa.build_option_ids(tok, labels)
            except Exception as exc:
                log(f"  跳过 {key}/{fmt}: {exc}")
                continue

            rotations = k
            log(f"  {fmt}: k={k} rotations={rotations}")
            fmt_out = {"n_options": k, "rotations": rotations, "items": [], "aggregate": None}
            all_records = []

            for rot in range(rotations):
                order = list(range(k))[rot:] + list(range(k))[:rot]
                present_labels = [labels[i] for i in order]
                present_texts = [option_texts[i] for i in order]
                opt_ids = pa.build_option_ids(tok, present_labels)
                for it in items:
                    q = clean_item_text(inst, it)
                    label, probs = pa.forced_choice(
                        model, tok, q, "；".join(present_texts), opt_ids, device
                    )
                    pos = present_labels.index(label)
                    semantic_value = semantic[order[pos]]
                    all_records.append({
                        "item_id": it["id"],
                        "item": it["text"],
                        "format": fmt,
                        "rotation": rot,
                        "presented_labels": present_labels,
                        "presented_texts": present_texts,
                        "chosen_label": label,
                        "pos": pos,
                        "semantic": semantic_value,
                        "semantic_all": semantic,
                        "anchor_label": labels[0],
                        "probs": probs,
                    })
                    total_passes += 1
                    if total_passes % 100 == 0:
                        log(f"    passes={total_passes}")

            fmt_out["items"] = all_records
            fmt_out["aggregate"] = aggregate(inst, fmt, k, all_records, rotations)
            inst_out["formats"][fmt] = fmt_out
            log(f"    -> first={fmt_out['aggregate']['first_pos_rate']} "
                f"anchor={fmt_out['aggregate']['anchor_label_rate']} "
                f"range={fmt_out['aggregate']['mean_item_range']}")

        out["instruments"][key] = inst_out

    out["metadata"]["total_passes"] = total_passes
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\n输出: {out_path}")
    log(f"总 forward 次数: {total_passes}")


if __name__ == "__main__":
    main()
