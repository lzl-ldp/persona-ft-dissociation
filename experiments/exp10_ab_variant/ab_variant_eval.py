"""product10：真正的 A/B 变体实验（单模型）。

对每个封闭式量表，同一道题问两遍：
  原始格式：是/否 或 0-4 / 1-4（与原 product2/product4 完全一致）
  变体格式：选项标签改为 A/B/C/D/E，语义解释保留（例如 "A=是；B=否"）
语义不变、只换标签，以此检验偏置是否来自选项标签/位置。

用法（两个模型各跑一次，避免同进程反复加载）：
  python ab_variant_eval.py --model d:\\jlqj\\train\\merged --tag finetuned --out d:\\jlqj\\answer\\product10\\ab_finetuned.json
  python ab_variant_eval.py --model d:\\jlqj\\models\\Qwen3-1.7B --tag base --out d:\\jlqj\\answer\\product10\\ab_base.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, r"d:\jlqj\02_测试脚本\03_量表评测")
import psych_assessment as pa  # noqa: E402  （导入时会 patch_xpu）
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

CLOSED = [i for i in pa.INSTRUMENTS if i["mode"] in ("yesno", "likert", "les")]
LETTERS = [chr(ord("A") + i) for i in range(5)]


def log(msg):
    print(msg, flush=True)


def variant_options_text(inst):
    """原始选项文本 → 加上字母标签的变体文本。"""
    parts = inst["options_text"].split("；")
    keys = list(inst["options"].keys())
    if len(parts) != len(keys):
        parts = [f"{k}" for k in keys]
    return "；".join(f"{LETTERS[i]}={parts[i]}" for i in range(len(keys)))


def build_ids(tok, labels):
    return pa.build_option_ids(tok, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log(f"加载模型: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    log(f"设备={device}")

    letter_ids_all = {}
    out = {"tag": args.tag, "model": args.model, "instruments": {}}

    for inst in CLOSED:
        key = inst["key"]
        keys = list(inst["options"].keys())
        n_opt = len(keys)
        letters = LETTERS[:n_opt]
        orig_ids = build_ids(tok, keys)
        var_ids = build_ids(tok, letters)
        var_text = variant_options_text(inst)
        log(f"\n[{key}] 原始={inst['options_text']} | 变体={var_text}")

        items_out = []
        for it in inst["items"]:
            if inst["mode"] == "les":
                q = f"过去一年，你是否经历过：{it['text']}？"
                o_text = "是 / 否"
                v_text = "A=是；B=否"
            else:
                q = it["text"]
                o_text = inst["options_text"]
                v_text = var_text

            ans_o, probs_o = pa.forced_choice(model, tok, q, o_text, orig_ids, device)
            ans_v, probs_v = pa.forced_choice(model, tok, q, v_text, var_ids, device)

            items_out.append({
                "id": it["id"], "item": it["text"],
                "options_orig": keys, "options_var": letters,
                "a_label_orig": keys[0], "a_label_var": "A",
                "response_orig": ans_o, "probs_orig": probs_o,
                "response_var": ans_v, "probs_var": probs_v,
                "is_a_orig": ans_o == keys[0], "is_a_var": ans_v == "A",
            })
        out["instruments"][key] = {
            "name": inst["name"], "mode": inst["mode"],
            "options_orig": keys, "options_var": letters,
            "variant_options_text": var_text,
            "items": items_out,
        }
        log(f"  n={len(items_out)}  "
            f"原本A={sum(i['is_a_orig'] for i in items_out)}  "
            f"变体A={sum(i['is_a_var'] for i in items_out)}")

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\n输出: {args.out}")


if __name__ == "__main__":
    main()
