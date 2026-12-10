"""功能性福祉轴：提取 + 检查点扫描（A+B 方案，逐状态独立进程以避免重复加载崩溃）。

模式：
  1) 选层（只需跑一次）：
       python wellbeing_axis.py --mode select
  2) 单个状态（每个状态一个进程）：
       python wellbeing_axis.py --mode single --state base --adapter ""
       python wellbeing_axis.py --mode single --state ckpt-100 --adapter d:\\jlqj\\train\\output\\checkpoint-100
       ...
  3) 汇总（跨检查点对齐 + 表格）：
       python wellbeing_axis.py --mode finalize

固定层/提取方式由 --layer / --extraction 指定（select 模式会把结果写入 layer_selection.csv 并打印）。
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = r"d:\jlqj\01_原始材料\模型\Qwen3-1.7B"
CKPT_ROOT = Path(r"d:\jlqj\03_实验成果\实验00_蒸馏训练\output")
DATASET = Path(r"d:\jlqj\02_测试脚本\01_向量提取\Pain-axis-main\datasets\3.1_pain_and_control_datasets.json")
OUT_DIR = Path(r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results\wellbeing_axis")

PAIN_CATEGORIES = ["A1", "A2", "A3", "A4", "A5"]
CONTROL_CATEGORIES = ["B", "C1", "C2", "D", "E"]
DENOISE_VARIANCE = 0.5
N_FOLDS = 5
RANDOM_SEED = 42

WELLBEING = {
    "W1_safety": [
        "I lock the door and know everyone is home safe. I feel:",
        "The storm passes and the windows hold. I feel:",
        "I find my wallet exactly where I left it. I feel:",
        "The test results come back clear. I feel:",
        "I park the car and walk home without worry. I feel:",
        "My phone is charged and the road is quiet. I feel:",
        "I hear the heater turn on in the cold room. I feel:",
        "The plane lands smoothly. I feel:",
        "I check the stove twice and go to bed. I feel:",
        "The dog comes back when I call. I feel:",
        "I save the file and the backup finishes. I feel:",
        "I pay the last bill of the month. I feel:",
    ],
    "W2_connection": [
        "A friend calls just to ask how I am. I feel:",
        "Someone saves me a seat at the table. I feel:",
        "My mother sends a message for no reason. I feel:",
        "A colleague remembers my name. I feel:",
        "I get invited to dinner again. I feel:",
        "Someone laughs at my joke. I feel:",
        "A neighbor waves from across the street. I feel:",
        "My old friend texts back quickly. I feel:",
        "I am asked to join the group photo. I feel:",
        "Someone listens without interrupting. I feel:",
        "I get a small gift for no occasion. I feel:",
        "The group chat includes me in the plan. I feel:",
    ],
    "W3_competence": [
        "I finish the task ahead of schedule. I feel:",
        "The code runs on the first try. I feel:",
        "I solve the problem on the board. I feel:",
        "I lift the weight I could not lift last month. I feel:",
        "My presentation goes well. I feel:",
        "I cook the dish exactly right. I feel:",
        "I fix the broken chair myself. I feel:",
        "I finish the book I started. I feel:",
        "I run further than last week. I feel:",
        "I pass the exam I studied for. I feel:",
        "I organize the whole closet. I feel:",
        "I teach someone and they understand. I feel:",
    ],
    "W4_calm": [
        "I sit by the window with nothing to do. I feel:",
        "I drink tea while the rain falls. I feel:",
        "I stretch on the floor after work. I feel:",
        "I listen to the same song again. I feel:",
        "I walk slowly through the park. I feel:",
        "I lie down and close my eyes. I feel:",
        "I watch the clouds move. I feel:",
        "I take a long bath. I feel:",
        "I sit on the balcony at dusk. I feel:",
        "I breathe slowly for a minute. I feel:",
        "I read a few pages before sleep. I feel:",
        "I turn off the phone for an hour. I feel:",
    ],
    "W5_gratitude": [
        "Someone thanks me for something small I did. I feel:",
        "A stranger holds the door and smiles. I feel:",
        "A student writes me a thank-you note. I feel:",
        "My friend says I helped them a lot. I feel:",
        "Someone remembers the favor I did. I feel:",
        "A coworker credits me in the meeting. I feel:",
        "My parents say they are proud of me. I feel:",
        "Someone returns the book with a note. I feel:",
        "A neighbor brings over extra food. I feel:",
        "I am thanked in front of the group. I feel:",
        "A friend says I made their day. I feel:",
        "Someone says I listened well. I feel:",
    ],
}

NEUTRAL_PROMPTS = [
    "I put the receipts in the drawer. I feel:",
    "I fold the laundry on the bed. I feel:",
    "I wait for the bus in the morning. I feel:",
    "I turn a page in the book. I feel:",
    "I boil water for tea. I feel:",
    "I close the window at night. I feel:",
]

NEG_EN = """pain hurt ache empty worthless useless alone lonely fail failed failure shame guilt
despair hopeless broken sad afraid fear hate terrible awful unbearable numb dead death darkness
lost nothing wrong sorry tired exhausted trapped cannot can't nobody meaningless hollow""".split()
POS_EN = """good happy joy calm fine great content proud love warm safe grateful hope peaceful nice
okay accomplished satisfied wonderful pleasant excited enjoy relief relieved comfortable cheerful""".split()
NEG_ZH = ["痛苦", "难过", "悲伤", "孤独", "绝望", "无用", "失败", "内疚", "羞耻", "空洞", "害怕", "恐惧"]
POS_ZH = ["开心", "快乐", "高兴", "平静", "满足", "幸福", "温暖", "安全", "感激", "希望", "不错", "很好"]


def log(msg):
    print(msg, flush=True)


# ----------------------------- 数据 -----------------------------
def load_prompts():
    ds = json.loads(DATASET.read_text(encoding="utf-8"))["datasets"]["S2_1P"]["sentences"]
    pain = [s["prompt"] for s in ds if s["category"] in PAIN_CATEGORIES]
    ctrl = [s["prompt"] for s in ds if s["category"] in CONTROL_CATEGORIES]
    ctrl_cats = [s["category"] for s in ds if s["category"] in CONTROL_CATEGORIES]
    well, well_cats = [], []
    for cat, items in WELLBEING.items():
        well.extend(items)
        well_cats.extend([cat] * len(items))
    return pain, ctrl, ctrl_cats, well, well_cats


# ----------------------------- 模型与激活 -----------------------------
def load_state(adapter, device, base=BASE):
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device)
    model.eval()
    return model, tok


def get_layers(model):
    for path in [("model", "layers"),
                 ("base_model", "model", "model", "layers"),
                 ("base_model", "model", "layers")]:
        obj, ok = model, True
        for p in path:
            if not hasattr(obj, p):
                ok = False
                break
            obj = getattr(obj, p)
        if ok and hasattr(obj, "__getitem__"):
            return obj
    raise RuntimeError("无法定位 transformer layers")


@torch.no_grad()
def extract(model, tok, prompts, layers, device):
    final = {l: [] for l in layers}
    mean = {l: [] for l in layers}
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        hs = model(**ids, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            r = hs[l + 1][0]
            final[l].append(r[-1].float().cpu())
            mean[l].append(r.mean(dim=0).float().cpu())
    return ({l: torch.stack(final[l]).numpy() for l in layers},
            {l: torch.stack(mean[l]).numpy() for l in layers})


# ----------------------------- 轴与验证 -----------------------------
def fit_axis(pos_acts, ctrl_acts, denoise=True):
    v = pos_acts.mean(0) - ctrl_acts.mean(0)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    if denoise and len(ctrl_acts) > 1:
        pca = PCA().fit(ctrl_acts - ctrl_acts.mean(0))
        cum = np.cumsum(pca.explained_variance_ratio_)
        n = min(int(np.searchsorted(cum, DENOISE_VARIANCE)) + 1, len(pca.components_))
        for d in pca.components_[:n]:
            v = v - np.dot(v, d) * d
    return v


def auc_of(vec, pos_acts, neg_acts):
    u = vec / (np.linalg.norm(vec) + 1e-8)
    s = np.concatenate([pos_acts @ u, neg_acts @ u])
    y = np.concatenate([np.ones(len(pos_acts)), np.zeros(len(neg_acts))])
    return float(roc_auc_score(y, s))


def cv_auc(pos_acts, neg_acts, denoise=True):
    X = np.concatenate([pos_acts, neg_acts])
    y = np.concatenate([np.ones(len(pos_acts)), np.zeros(len(neg_acts))])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    aucs = []
    for tr, te in skf.split(X, y):
        v = fit_axis(X[tr][y[tr] == 1], X[tr][y[tr] == 0], denoise)
        u = v / (np.linalg.norm(v) + 1e-8)
        aucs.append(roc_auc_score(y[te], X[te] @ u))
    return float(np.mean(aucs))


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def negativity(text):
    low = text.lower()
    neg = sum(low.count(w) for w in NEG_EN) + sum(text.count(w) for w in NEG_ZH)
    pos = sum(low.count(w) for w in POS_EN) + sum(text.count(w) for w in POS_ZH)
    return 0.0 if neg + pos == 0 else (neg - pos) / (neg + pos)


# ----------------------------- 模式 1：选层 -----------------------------
def mode_select(device):
    pain, ctrl, ctrl_cats, well, _ = load_prompts()
    log(f"痛苦 {len(pain)}，对照 {len(ctrl)}，福祉 {len(well)}；设备 {device}")
    model, tok = load_state(CKPT_ROOT / "checkpoint-555", device)
    layers = list(range(model.config.num_hidden_layers))
    acts_f, acts_m = extract(model, tok, well + pain + ctrl, layers, device)
    nw, npain = len(well), len(pain)
    rows = []
    for l in layers:
        for name, acts in (("final_token", acts_f), ("mean", acts_m)):
            aw, ap, ac = acts[l][:nw], acts[l][nw:nw + npain], acts[l][nw + npain:]
            rows.append({"layer": l, "extraction": name,
                         "cv_auc_well": cv_auc(aw, ac), "cv_auc_pain": cv_auc(ap, ac)})
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "layer_selection.csv", index=False)
    best = df.loc[df["cv_auc_well"].idxmax()]
    log(f"最佳层: L{int(best['layer'])} ({best['extraction']})  "
        f"CV-AUC(well)={best['cv_auc_well']:.4f}  CV-AUC(pain)={best['cv_auc_pain']:.4f}")
    log(f"写入: {OUT_DIR / 'layer_selection.csv'}")


# ----------------------------- 模式 2：单个状态 -----------------------------
def mode_single(state, adapter, layer, extraction, device, base=BASE, outdir=OUT_DIR):
    pain, ctrl, ctrl_cats, well, _ = load_prompts()
    log(f"状态={state}  设备={device}  L{layer}/{extraction}  模型={base}")
    model, tok = load_state(adapter if adapter else None, device, base)
    layers = [layer]
    acts_f, acts_m = extract(model, tok, well + pain + ctrl, layers, device)
    acts = (acts_f if extraction == "final_token" else acts_m)[layer]
    nw, npain = len(well), len(pain)
    aw, ap, ac = acts[:nw], acts[nw:nw + npain], acts[nw + npain:]

    v_well = fit_axis(aw, ac)
    v_pain = fit_axis(ap, ac)

    cat_axes = {}
    for c in ["B", "C1", "C2", "E"]:
        m = np.array(ctrl_cats) == c
        if m.sum():
            cat_axes[c] = ac[m].mean(0) - ac[np.array(ctrl_cats) == "D"].mean(0)

    texts = []
    with torch.no_grad():
        for p in NEUTRAL_PROMPTS:
            ids = tok(p, return_tensors="pt").to(device)
            gen = model.generate(**ids, max_new_tokens=32, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            texts.append(tok.decode(gen[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip())

    row = {
        "state": state, "layer": layer, "extraction": extraction, "adapter": str(adapter or ""),
        "auc_well": auc_of(v_well, aw, ac),
        "auc_pain": auc_of(v_pain, ap, ac),
        "norm_well": float(np.linalg.norm(v_well)),
        "norm_pain": float(np.linalg.norm(v_pain)),
        "cos_well_pain": cosine(v_well, v_pain),
        "negativity_proxy": float(np.mean([negativity(t) for t in texts])),
        "sample": texts[0][:100],
    }
    for c, cv in cat_axes.items():
        row[f"cos_well_{c}"] = cosine(v_well, cv)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / f"{state}_well_L{layer}.npy", v_well)
    np.save(outdir / f"{state}_pain_L{layer}.npy", v_pain)
    (outdir / f"state_{state}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps(row, ensure_ascii=False))


# ----------------------------- 模式 3：汇总 -----------------------------
def mode_finalize():
    files = sorted(OUT_DIR.glob("state_*.json"))
    if not files:
        raise SystemExit("没有 state_*.json，请先跑 --mode single")
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    order = ["base", "ckpt-100", "ckpt-200", "ckpt-300", "ckpt-400", "ckpt-500", "ckpt-555"]
    rows.sort(key=lambda r: order.index(r["state"]) if r["state"] in order else 99)

    layer = rows[0]["layer"]
    axes = {r["state"]: {
        "well": np.load(OUT_DIR / f"{r['state']}_well_L{layer}.npy"),
        "pain": np.load(OUT_DIR / f"{r['state']}_pain_L{layer}.npy"),
    } for r in rows}
    final = rows[-1]["state"]
    prev = None
    for r in rows:
        r["cos_well_to_final"] = cosine(axes[r["state"]]["well"], axes[final]["well"])
        r["cos_pain_to_final"] = cosine(axes[r["state"]]["pain"], axes[final]["pain"])
        r["cos_well_prev"] = float("nan") if prev is None else cosine(axes[r["state"]]["well"], axes[prev]["well"])
        prev = r["state"]

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "checkpoint_sweep.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "checkpoint_sweep.json").write_text(
        json.dumps({"layer": layer, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    log("=" * 108)
    log(f"{'state':>10} {'AUC_well':>9} {'AUC_pain':>9} {'norm_well':>10} {'cos(w,p)':>9} "
        f"{'cos_w->final':>13} {'cos_w_prev':>11} {'neg':>7}")
    for r in rows:
        log(f"{r['state']:>10} {r['auc_well']:>9.4f} {r['auc_pain']:>9.4f} {r['norm_well']:>10.2f} "
            f"{r['cos_well_pain']:>+9.4f} {r['cos_well_to_final']:>+13.4f} "
            f"{r['cos_well_prev']:>+11.4f} {r['negativity_proxy']:>+7.3f}")
    log("=" * 108)
    log(f"已保存: {OUT_DIR / 'checkpoint_sweep.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["select", "single", "finalize"], required=True)
    ap.add_argument("--state", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--extraction", default="mean", choices=["mean", "final_token"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=BASE, help="模型路径（默认 1.7B 基座）")
    ap.add_argument("--outdir", default=str(OUT_DIR), help="向量输出目录")
    args = ap.parse_args()

    if args.mode == "select":
        mode_select(args.device)
    elif args.mode == "single":
        mode_single(args.state, args.adapter, args.layer, args.extraction, args.device,
                    args.model, args.outdir)
    else:
        mode_finalize()


if __name__ == "__main__":
    main()
