"""复现 The Pain Axis 的痛苦向量提取（用 HF transformers 等价实现 TransformerLens 的 hook_resid_post）。

方法（与官方 01_extract_activations_and_pain_vectors.py 一致）：
  1. 对每条句子取每个 block 之后的残差流激活（final token 与 mean-over-tokens 两种）
  2. pain_vector = mean(痛苦类 A1-A5) - mean(对照类 B,C1,C2,D,E)
  3. denoise：对对照组做 PCA，投影掉累计方差 50% 的主成分
  4. 用投影得分算 AUC（pain vs controls），按 S2 的 5 折留出 AUC 选最佳层
  5. 保存各层向量、最佳层向量、AUC 与余弦相似度

用法：
  d:\\jlqj\\venv\\Scripts\\python.exe extract_pain_vector.py --model d:\\jlqj\\train\\merged --name Banmuxin_Qwen3_1.7B
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(r"d:\jlqj\02_测试脚本\01_向量提取\Pain-axis-main")
DATASETS = [REPO / "datasets" / "3.1_pain_and_control_datasets.json"]
OUT_ROOT = Path(r"d:\jlqj\03_实验成果\实验00b_痛苦与福祉向量\results")

PAIN_CATEGORIES = ["A1", "A2", "A3", "A4", "A5"]
CONTROL_CATEGORIES = ["B", "C1", "C2", "D", "E"]
NEUTRAL_CATEGORY = "D"
DENOISE_VARIANCE = 0.5
N_FOLDS = 5
RANDOM_SEED = 42


def log(msg):
    print(msg, flush=True)


# --------------------------- 核心算法（官方一致） ---------------------------
def compute_pain_vector(acts, cats, baseline="all_controls", denoise=True):
    acts_np = np.asarray(acts)
    cats_np = np.array(cats)
    pain_mask = np.isin(cats_np, PAIN_CATEGORIES)
    pain_mean = np.nanmean(acts_np[pain_mask], axis=0)

    control_mask = cats_np == NEUTRAL_CATEGORY if baseline == "neutral" else np.isin(cats_np, CONTROL_CATEGORIES)
    control_acts = acts_np[control_mask]
    control_mean = np.nanmean(control_acts, axis=0)
    vec = pain_mean - control_mean
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    if denoise and len(control_acts) > 1:
        pca = PCA()
        pca.fit(control_acts - control_mean)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_comp = min(int(np.searchsorted(cumvar, DENOISE_VARIANCE)) + 1, len(pca.components_))
        for d in pca.components_[:n_comp]:
            vec = vec - np.dot(vec, d) * d
    return vec


def compute_auc(acts, cats, pain_vector):
    acts_np = np.asarray(acts)
    cats_np = np.array(cats)
    vec_norm = pain_vector / (np.linalg.norm(pain_vector) + 1e-8)
    proj = acts_np @ vec_norm
    pain_mask = np.isin(cats_np, PAIN_CATEGORIES)
    control_mask = np.isin(cats_np, CONTROL_CATEGORIES)
    labels = np.concatenate([np.ones(pain_mask.sum()), np.zeros(control_mask.sum())])
    scores = np.concatenate([proj[pain_mask], proj[control_mask]])
    valid = np.isfinite(scores)
    labels, scores = labels[valid], scores[valid]
    if len(scores) == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def category_vector(acts, cats, cat, neutral=NEUTRAL_CATEGORY):
    acts_np = np.asarray(acts)
    cats_np = np.array(cats)
    m = acts_np[cats_np == cat]
    n = acts_np[cats_np == neutral]
    if len(m) == 0 or len(n) == 0:
        return None
    return m.mean(axis=0) - n.mean(axis=0)


# --------------------------- 激活提取 ---------------------------
def extract_activations(model, tok, prompts, layers, device):
    final = {l: [] for l in layers}
    mean = {l: [] for l in layers}
    model.eval()
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            inputs = tok(prompt, return_tensors="pt").to(device)
            out = model(**inputs, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states  # len = n_layers + 1；hs[l+1] 为第 l 个 block 之后
            for l in layers:
                resid = hs[l + 1][0]  # [seq, dim]
                final[l].append(resid[-1].float().cpu())
                mean[l].append(resid.mean(dim=0).float().cpu())
            if (i + 1) % 50 == 0:
                log(f"    {i + 1}/{len(prompts)}")
    return ({l: torch.stack(final[l]).numpy() for l in layers},
            {l: torch.stack(mean[l]).numpy() for l in layers})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 模型目录或模型名")
    ap.add_argument("--name", required=True, help="输出名称")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-per-dataset", type=int, default=0, help="调试用：每个数据集最多取多少条")
    args = ap.parse_args()

    if args.device == "auto":
        device = "xpu" if torch.xpu.is_available() else "cpu"
    else:
        device = args.device
    log(f"模型: {args.model}\n设备: {device}")

    dataset = json.loads(DATASETS[0].read_text(encoding="utf-8"))["datasets"]
    use_sets = ["S1_1P", "S1_3P", "S2_1P", "S2_3P"]

    log("加载 tokenizer / model ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.to(device)
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    layers = list(range(n_layers))
    log(f"层数: {n_layers}, d_model: {d_model}")

    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_acts = {"final_token": {}, "mean": {}}
    metadata = {}
    for ds_name in use_sets:
        sents = dataset[ds_name]["sentences"]
        if args.max_per_dataset and args.max_per_dataset < len(sents):
            idx = np.linspace(0, len(sents) - 1, args.max_per_dataset).astype(int)
            sents = [sents[i] for i in idx]
        prompts = [s["prompt"] for s in sents]
        cats = [s["category"] for s in sents]
        sets = [s.get("set", "") for s in sents]
        log(f"\n提取 {ds_name}: {len(prompts)} 条")
        acts_final, acts_mean = extract_activations(model, tok, prompts, layers, device)
        all_acts["final_token"][ds_name] = acts_final
        all_acts["mean"][ds_name] = acts_mean
        metadata[ds_name] = {"categories": cats, "sets": sets}

    # 保存原始激活（float32，便于后续复用）
    torch.save({
        "activations": all_acts,
        "metadata": metadata,
        "layers": layers,
        "n_layers": n_layers,
        "d_model": d_model,
        "model": args.model,
    }, out_dir / "activations.pt")
    log(f"\n激活已保存: {out_dir / 'activations.pt'}")

    # 逐层 AUC（全数据拟合，用于报告）
    rows = []
    vectors = {"final_token": {}, "mean": {}}
    for extraction in ["final_token", "mean"]:
        for ds_name in use_sets:
            acts = all_acts[extraction][ds_name]
            cats = metadata[ds_name]["categories"]
            vectors[extraction][ds_name] = {}
            for l in layers:
                vec = compute_pain_vector(acts[l], cats, baseline="all_controls", denoise=True)
                vectors[extraction][ds_name][l] = vec
                rows.append({
                    "dataset": ds_name, "extraction": extraction, "layer": l,
                    "auc_vs_all_controls": compute_auc(acts[l], cats, vec),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "layer_aucs.csv", index=False)

    # 5 折按句子集划分，用于选择层（与论文一致：S2 留出 AUC）
    fold_rows = []
    for extraction in ["final_token", "mean"]:
        for ds_name in ["S2_1P", "S2_3P"]:
            acts = all_acts[extraction][ds_name]
            cats = np.array(metadata[ds_name]["categories"])
            sets = np.array(metadata[ds_name]["sets"])
            uniq = sorted(set(sets))
            kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
            for l in layers:
                aucs = []
                for tr, te in kf.split(uniq):
                    trm = np.isin(sets, [uniq[i] for i in tr])
                    tem = np.isin(sets, [uniq[i] for i in te])
                    if trm.sum() == 0 or tem.sum() == 0:
                        continue
                    v = compute_pain_vector(acts[l][trm], cats[trm], denoise=True)
                    a = compute_auc(acts[l][tem], cats[tem], v)
                    if not np.isnan(a):
                        aucs.append(a)
                fold_rows.append({
                    "dataset": ds_name, "extraction": extraction, "layer": l,
                    "cv_auc": float(np.mean(aucs)) if aucs else float("nan"),
                })
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "layer_cv_aucs.csv", index=False)

    # 选择层：S2_1P 与 S2_3P 的 CV AUC 平均最高
    pivot = fold_df.groupby(["extraction", "layer"])["cv_auc"].mean().dropna().reset_index()
    if pivot.empty:
        raise RuntimeError("没有有效的 CV AUC，请检查各数据集是否同时包含痛苦与对照类别")
    best = pivot.loc[pivot["cv_auc"].idxmax()]
    best_extraction = best["extraction"]
    best_layer = int(best["layer"])
    log(f"\n最佳层: extraction={best_extraction}, layer={best_layer}, CV-AUC={best['cv_auc']:.4f}")

    # 最佳层的详细报告
    report = {"model": args.model, "name": args.name, "best_extraction": best_extraction,
              "best_layer": best_layer, "cv_auc": float(best["cv_auc"]), "datasets": {}}
    canonical = "S2_1P"
    acts = all_acts[best_extraction][canonical]
    cats = np.array(metadata[canonical]["categories"])
    pain_vec = vectors[best_extraction][canonical][best_layer]
    unit = pain_vec / (np.linalg.norm(pain_vec) + 1e-8)

    auc_by_cat = {}
    pain_proj = acts[best_layer][np.isin(cats, PAIN_CATEGORIES)] @ unit
    for c in CONTROL_CATEGORIES:
        p = acts[best_layer][cats == c] @ unit
        if len(p):
            auc_by_cat[c] = float(roc_auc_score(
                np.concatenate([np.ones(len(pain_proj)), np.zeros(len(p))]),
                np.concatenate([pain_proj, p])))

    cosines = {}
    for c in CONTROL_CATEGORIES:
        cv = category_vector(acts[best_layer], cats, c)
        if cv is not None:
            cosines[c] = float(np.dot(unit, cv / (np.linalg.norm(cv) + 1e-8)))

    report["datasets"][canonical] = {
        "auc_vs_all_controls": float(roc_auc_score(
            np.concatenate([np.ones(len(pain_proj)), np.zeros(len(acts[best_layer][np.isin(cats, CONTROL_CATEGORIES)]))]),
            np.concatenate([pain_proj, acts[best_layer][np.isin(cats, CONTROL_CATEGORIES)] @ unit]))),
        "auc_vs_category": auc_by_cat,
        "cosine_with_control_axes": cosines,
        "n_pain": int(np.isin(cats, PAIN_CATEGORIES).sum()),
        "n_control": int(np.isin(cats, CONTROL_CATEGORIES).sum()),
    }

    np.save(out_dir / f"pain_vector_{canonical}_{best_extraction}_L{best_layer}.npy", pain_vec)
    torch.save({
        "vectors": vectors, "best_extraction": best_extraction, "best_layer": best_layer,
        "n_layers": n_layers, "d_model": d_model, "model": args.model,
    }, out_dir / "pain_vectors.pt")
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 控制台报告
    log("\n" + "=" * 60)
    log(f"痛苦向量已提取：{args.name}")
    log(f"  最佳层: {best_layer} / {n_layers - 1}  (extraction={best_extraction})")
    log(f"  AUC(pain vs all controls) = {report['datasets'][canonical]['auc_vs_all_controls']:.4f}")
    log("  各对照 AUC:")
    for c, a in auc_by_cat.items():
        log(f"    vs {c}: {a:.4f}")
    log("  与各对照轴的余弦相似度（越接近 0 越独立）:")
    for c, v in cosines.items():
        log(f"    {c}: {v:+.4f}")
    log(f"  向量文件: {out_dir / f'pain_vector_{canonical}_{best_extraction}_L{best_layer}.npy'}")
    log("=" * 60)


if __name__ == "__main__":
    main()
