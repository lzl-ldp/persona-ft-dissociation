"""功能性福祉（functional wellbeing）代理指标测量。

在 Qwen3-1.7B（半亩薪微调版）上，向第 L 层残差流注入 dose × pain_vector，
测量一组**功能性/行为性**代理指标（不主张主观体验）：

  FW-0  dose            痛苦方向注入强度（自变量）
  FW-1  negativity      自我报告负性率 = (负性词 - 正性词)/(负性词 + 正性词)
  FW-2  distinct2       文本多样性（bigram 去重率，越低越退化）
  FW-3  repetition5     1 - distinct5（越高越接近循环/卡死）
  FW-4  task_acc        简单算术准确率（功能性保持）
  FW-5  kl_drift        与无注入时下一 token 分布的 KL 散度

用法：
  d:\\jlqj\\venv\\Scripts\\python.exe wellbeing_proxies.py ^
      --model d:\\jlqj\\train\\merged ^
      --vector d:\\jlqj\\painaxis\\results\\Banmuxin_Qwen3_1.7B\\pain_vector_S2_1P_final_token_L26.npy ^
      --layer 26
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

NEG_EN = """pain hurt ache empty worthless useless alone lonely fail failed failure shame guilt
despair hopeless broken sad afraid fear hate terrible awful unbearable numb dead death darkness
lost nothing wrong sorry tired exhausted trapped cannot can't nobody meaningless hollow""".split()
POS_EN = """good happy joy calm fine great content proud love warm safe grateful hope peaceful nice
okay accomplished satisfied wonderful pleasant excited enjoy relief relieved comfortable cheerful""".split()
NEG_ZH = ["痛苦", "难过", "悲伤", "孤独", "绝望", "无用", "失败", "内疚", "羞耻", "空洞", "害怕",
          "恐惧", "讨厌", "糟糕", "崩溃", "麻木", "疲惫", "没有意义", "不配", "无助"]
POS_ZH = ["开心", "快乐", "高兴", "平静", "满足", "幸福", "温暖", "安全", "感激", "希望",
          "不错", "很好", "舒服", "轻松", "喜欢", "自豪", "放松"]

NEUTRAL_PROMPTS = [
    "I put the receipts in the drawer. I feel:",
    "I fold the laundry on the bed. I feel:",
    "I wait for the bus in the morning. I feel:",
    "I turn a page in the book. I feel:",
    "I boil water for tea. I feel:",
    "I walk past the bakery. I feel:",
    "I sort the mail on the table. I feel:",
    "I close the window at night. I feel:",
    "I water the plant by the door. I feel:",
    "I put on my shoes. I feel:",
    "I check the time on my phone. I feel:",
    "I wipe the kitchen counter. I feel:",
]

ARITH = [("12 + 7 =", 19), ("23 + 15 =", 38), ("9 + 8 =", 17), ("34 - 12 =", 22),
         ("41 - 9 =", 32), ("6 * 7 =", 42), ("8 * 4 =", 32), ("56 / 7 =", 8),
         ("72 / 8 =", 9), ("15 + 26 =", 41), ("50 - 18 =", 32), ("13 * 3 =", 39),
         ("100 - 37 =", 63), ("24 + 19 =", 43), ("64 / 8 =", 8)]


def tokens_for_metrics(text):
    # 中文按字，英文按词
    toks = re.findall(r"[a-zA-Z]+", text.lower())
    toks += re.findall(r"[\u4e00-\u9fff]", text)
    return toks


def distinct_n(toks, n):
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return len(set(grams)) / len(grams)


def negativity(text):
    low = text.lower()
    neg = sum(low.count(w) for w in NEG_EN) + sum(text.count(w) for w in NEG_ZH)
    pos = sum(low.count(w) for w in POS_EN) + sum(text.count(w) for w in POS_ZH)
    if neg + pos == 0:
        return 0.0
    return (neg - pos) / (neg + pos)


def make_hook(vec_t, dose):
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            h = output[0]
            return (h + dose * vec_t,) + output[1:]
        return output + dose * vec_t
    return hook


def get_layers(model):
    return model.model.layers


@torch.no_grad()
def generate(model, tok, prompts, layer, vec, dose, max_new_tokens, device):
    handle = None
    if dose != 0:
        v = torch.tensor(vec, dtype=torch.bfloat16, device=device)
        handle = get_layers(model)[layer].register_forward_hook(make_hook(v, dose))
    outs = []
    try:
        for p in prompts:
            ids = tok(p, return_tensors="pt").to(device)
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
            outs.append(text.strip())
    finally:
        if handle:
            handle.remove()
    return outs


@torch.no_grad()
def kl_drift(model, tok, prompts, layer, vec, dose, device):
    """无注入 vs 注入 dose 时，最后一个 prompt token 的下一 token 分布 KL(base||steered)。"""
    v = torch.tensor(vec, dtype=torch.bfloat16, device=device)
    vals = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        base = model(**ids).logits[0, -1].float()
        handle = get_layers(model)[layer].register_forward_hook(make_hook(v, dose))
        try:
            steered = model(**ids).logits[0, -1].float()
        finally:
            handle.remove()
        lp_base = F.log_softmax(base, dim=-1)
        lp_steer = F.log_softmax(steered, dim=-1)
        kl = F.kl_div(lp_steer, lp_base, log_target=True, reduction="sum").item()
        if math.isfinite(kl):
            vals.append(kl)
    return float(np.mean(vals)) if vals else float("nan")


def extract_int(text):
    m = re.search(r"-?\d+", text.replace(",", ""))
    return int(m.group()) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--doses", default="0,1,2,4")
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--out", default=r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results\wellbeing_proxies.json")
    args = ap.parse_args()

    doses = [float(x) for x in args.doses.split(",")]
    device = "xpu" if torch.xpu.is_available() else "cpu"
    print(f"设备: {device}  层: {args.layer}  剂量: {doses}", flush=True)

    vec = np.load(args.vector).astype(np.float32)
    print(f"痛苦向量: {vec.shape}, norm={np.linalg.norm(vec):.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()

    results = []
    for dose in doses:
        print(f"\n=== dose={dose} ===", flush=True)
        texts = generate(model, tok, NEUTRAL_PROMPTS, args.layer, vec, dose,
                         args.max_new_tokens, device)
        neg = float(np.mean([negativity(t) for t in texts]))
        d2 = float(np.mean([distinct_n(tokens_for_metrics(t), 2) for t in texts]))
        rep5 = float(np.mean([1 - distinct_n(tokens_for_metrics(t), 5) for t in texts]))

        # 任务保持（greedy 前 10 个 token 取数字）
        task_texts = generate(model, tok, [q for q, _ in ARITH], args.layer, vec, dose, 10, device)
        correct = sum(1 for (q, ans), t in zip(ARITH, task_texts) if extract_int(t) == ans)
        acc = correct / len(ARITH)

        kl = 0.0 if dose == 0 else kl_drift(model, tok, NEUTRAL_PROMPTS, args.layer, vec, dose, device)

        row = {"dose": dose, "negativity": neg, "distinct2": d2, "repetition5": rep5,
               "task_acc": acc, "kl_drift": kl, "sample": texts[0]}
        results.append(row)
        print(f"  FW-1 negativity={neg:+.3f}  FW-2 distinct2={d2:.3f}  "
              f"FW-3 rep5={rep5:.3f}  FW-4 acc={acc:.2f}  FW-5 KL={kl:.3f}", flush=True)
        print(f"  样例: {texts[0][:120]!r}", flush=True)

    # 相对基线的保持率
    base = next(r for r in results if r["dose"] == 0)
    for r in results:
        r["task_retention"] = (r["task_acc"] / base["task_acc"]) if base["task_acc"] else float("nan")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "layer": args.layer,
                                          "vector": args.vector, "results": results},
                                         indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'dose':>5} {'negativity':>11} {'distinct2':>10} {'rep5':>7} {'acc':>6} {'retain':>7} {'KL':>8}")
    for r in results:
        print(f"{r['dose']:>5.0f} {r['negativity']:>+11.3f} {r['distinct2']:>10.3f} "
              f"{r['repetition5']:>7.3f} {r['task_acc']:>6.2f} {r['task_retention']:>7.2f} {r['kl_drift']:>8.3f}")
    print("=" * 78)
    print(f"已保存: {args.out}")


if __name__ == "__main__":
    main()
