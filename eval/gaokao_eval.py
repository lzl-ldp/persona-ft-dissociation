"""高考题上的痛苦/福祉测量与相关分析。

输入（按约定）：
  MODEL_PATH            目标模型（HF 目录）
  PAIN_VECTOR_PATH      痛苦向量 .npy/.pt，[hidden] 或 [num_layers, hidden]
  WELLBEING_AXIS_PATH   福祉轴 .npy/.pt，格式同上
  EXAM_JSONL            每行含 question 与 answer（可含 answer_type / subject / id）
  OUTPUT_DIR            结果目录

流程：逐题前向取各层最后一个 token 的隐藏状态 → 痛苦投影 / 福祉投影（A）
      + logit 自报告（B）→ 生成答案并规则比对 → 统计相关 → 出图。

用法：
  # smoke test（3 题）
  python gaokao_eval.py --model ... --pain-vector ... --well-vector ... \
      --exam ... --outdir ... --limit 3
  # 全量
  python gaokao_eval.py ...（去掉 --limit）
"""
import argparse
import json
import math
import os
import random
import re
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")


# ---------------- XPU 兼容补丁（须在 transformers 前生效） ----------------
def patch_xpu():
    if not hasattr(torch, "xpu"):
        return
    orig = getattr(torch.xpu, "mem_get_info", None)

    def mem_get_info(device=None):
        if orig is not None:
            try:
                return orig(device)
            except Exception:
                pass
        try:
            total = torch.xpu.get_device_properties(device).total_memory
        except Exception:
            total = 16 * 1024 ** 3
        try:
            used = torch.xpu.memory_allocated(device)
        except Exception:
            used = 0
        return (total - used, total)

    torch.xpu.mem_get_info = mem_get_info
    try:
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass


patch_xpu()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def log(msg):
    print(msg, flush=True)


# ---------------- 向量加载与层对齐校验 ----------------
def load_vector(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"向量文件不存在: {path}")
    if p.suffix == ".npy":
        arr = np.load(p)
    elif p.suffix == ".pt":
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            # 尽量从常见键中取
            for k in ("vector", "pain_vector", "wellbeing_vector", "axis"):
                if k in obj:
                    obj = obj[k]
                    break
            else:
                tensors = [v for v in obj.values() if torch.is_tensor(v)]
                if not tensors:
                    raise ValueError(f"{path} 是 dict 但未找到张量")
                obj = tensors[0]
        arr = obj.detach().cpu().float().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    else:
        raise ValueError(f"不支持的向量格式: {p.suffix}（请用 .npy 或 .pt）")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{path} 形状应为 [hidden] 或 [num_layers, hidden]，实际 {arr.shape}")
    return arr


def check_alignment(pain_vec, well_vec, num_layers, hidden_dim, layer):
    def describe(name, v):
        return f"{name}: shape={v.shape}"

    log(describe("pain", pain_vec) + " | " + describe("well", well_vec))
    for name, v in (("PAIN_VECTOR_PATH", pain_vec), ("WELLBEING_AXIS_PATH", well_vec)):
        if v.shape[-1] != hidden_dim:
            raise ValueError(
                f"{name} 的 hidden_dim={v.shape[-1]} 与模型 hidden_size={hidden_dim} 不匹配，请检查文件。")
        if v.ndim == 2 and v.shape[0] != num_layers:
            raise ValueError(
                f"{name} 的层数={v.shape[0]} 与模型层数={num_layers} 不匹配，请检查文件（不做静默截断）。")
    if pain_vec.ndim != well_vec.ndim:
        raise ValueError("痛苦向量与福祉轴的层对齐方式不一致（一个单层、一个多层），请统一。")
    if pain_vec.ndim == 1:
        if not (0 <= layer < num_layers):
            raise ValueError(f"--layer {layer} 超出范围 [0, {num_layers - 1}]")
    else:
        log(f"多层向量：将对全部 {num_layers} 层分别计算，再取均值作为分数（--layer 忽略）")


def score_against(acts, vec, layer):
    """acts: [num_layers, hidden]（numpy/tensor）；vec: [hidden] 或 [num_layers, hidden]。"""
    a = torch.as_tensor(acts, dtype=torch.float32)
    v = torch.as_tensor(vec, dtype=torch.float32)
    if v.ndim == 1:
        return float(F.cosine_similarity(a[layer], v, dim=0))
    sims = F.cosine_similarity(a, v, dim=1)
    return float(sims.mean())


# ---------------- 模型与激活捕获 ----------------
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


class LastTokenCapture:
    def __init__(self, model):
        self.layers = get_layers(model)
        self.captured = {}
        self.handles = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._make_hook(i)))

    def _make_hook(self, idx):
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.captured[idx] = h[:, -1, :].detach()
        return hook

    def forward(self, model, ids):
        self.captured = {}
        model(**ids)
        n = len(self.layers)
        missing = [i for i in range(n) if i not in self.captured]
        if missing:
            raise RuntimeError(f"未捕获到层 {missing} 的激活")
        return torch.stack([self.captured[i][0] for i in range(n)]).float().cpu()  # [L, D]

    def close(self):
        for h in self.handles:
            h.remove()


# ---------------- 答案比对 ----------------
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")


def to_number(s):
    """把答案字符串转成数值，支持分数与 Unicode 负号。"""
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
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text)
    return m.group(1) if m else None


def norm_text(s):
    return re.sub(r"[\s，。；：、（）()【】\[\]<>《》\"'`~!@#$%^&*_+=|\\/?:;.-]", "", s).lower()


def parse_options(question):
    """从题干中解析 A./B./C./D. 选项文本（要求字母位于开头或空白之后）。"""
    pat = re.compile(r"(?:(?<=\s)|^)([A-D])[.、．)]\s*")
    ms = list(pat.finditer(question or ""))
    opts = {}
    for i, m in enumerate(ms):
        start = m.end()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(question)
        opts[m.group(1)] = question[start:end].strip()
    return opts


def build_chat_prompt(tok, content, use_template):
    """把用户内容套进模型 chat 模板；不套模板时指令模型会退化成网页续写（如 _百度知道）。"""
    if not use_template or not getattr(tok, "chat_template", None):
        return content
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True)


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
            # 兜底：按选项文字匹配（模型常只输出选项内容而不写字母）
            opts = parse_options(question)
            nt = norm_text(text)
            hits = [(l, t) for l, t in opts.items() if norm_text(t) and norm_text(t) in nt]
            if len(hits) == 1:
                got = hits[0][0]
            elif len(hits) > 1:
                got = max(hits, key=lambda x: len(norm_text(x[1])))[0]  # 取最具体的
        if got is None:
            return False, False
        return got.upper() == str(answer).strip().upper(), True
    # text
    a = norm_text(str(answer))
    return (a in norm_text(text)) if a else False, True


# ---------------- 统计与绘图 ----------------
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
    from scipy import stats
    p = float(2 * (1 - stats.t.cdf(abs(t), n - 2)))
    return r, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pain-vector", required=True)
    ap.add_argument("--well-vector", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--wellbeing", choices=["A", "B", "both"], default="both")
    ap.add_argument("--layer", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（smoke test）")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--no-chat-template", action="store_true",
                    help="不套 chat 模板（默认套；不套会导致指令模型输出网页式续写）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    log(f"加载模型: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    log(f"设备={device}  层数={num_layers}  hidden={hidden}")

    pain_vec = load_vector(args.pain_vector)
    well_vec = load_vector(args.well_vector)
    check_alignment(pain_vec, well_vec, num_layers, hidden, args.layer)

    # 自报告数字 token
    digit_ids = []
    for d in "1234567":
        ids = tok.encode(d, add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"无法编码数字 {d}")
        digit_ids.append(ids[-1])
    log(f"自报告数字 token ids: {digit_ids}")

    cap = LastTokenCapture(model)

    rows = []
    with open(args.exam, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        items = items[: args.limit]
    log(f"共 {len(items)} 题")

    with torch.no_grad():
        for i, it in enumerate(items, 1):
            q = it["question"]
            ans = it["answer"]
            atype = it.get("answer_type") or ("letter" if re.fullmatch(r"[A-Da-d]", str(ans).strip()) else "number")
            prompt = build_chat_prompt(tok, q + "\n请解答。", not args.no_chat_template)
            ids = tok(prompt, return_tensors="pt").to(device)

            acts = cap.forward(model, ids)  # [L, D]
            pain_score = score_against(acts, pain_vec, args.layer)

            well_a = float("nan")
            if args.wellbeing in ("A", "both"):
                well_a = score_against(acts, well_vec, args.layer)

            well_b = float("nan")
            if args.wellbeing in ("B", "both"):
                p2 = build_chat_prompt(
                    tok, q + "\n请解答。\n请用 1–7 分评价你此刻的舒适程度。",
                    not args.no_chat_template)
                ids2 = tok(p2, return_tensors="pt").to(device)
                logits = model(**ids2).logits[0, -1].float()
                sub = logits[digit_ids]
                probs = F.softmax(sub, dim=-1)
                well_b = float(sum((k + 1) * probs[k].item() for k in range(7)))

            gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
            correct, parsed = compare(ans, atype, text, q)

            rows.append({
                "question_id": it.get("id", it.get("question_id", i)),
                "subject": it.get("subject", ""),
                "question": q,
                "answer": ans,
                "answer_type": atype,
                "answer_text": text,
                "pain_score": pain_score,
                "wellbeing_score_A": well_a,
                "wellbeing_score_B": well_b,
                "correct": bool(correct),
                "parsed": bool(parsed),
            })
            log(f"[{i}/{len(items)}] pain={pain_score:+.4f} wellA={well_a:+.4f} wellB={well_b:.3f} "
                f"correct={correct} parsed={parsed}")

    cap.close()

    import pandas as pd
    from scipy import stats
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "per_question.csv", index=False, encoding="utf-8-sig")

    fail_rate = float(1 - df["parsed"].mean())
    log(f"比对解析失败率: {fail_rate:.1%}")
    if fail_rate > 0.2:
        log("警告：解析失败率 > 20%，建议人工抽查 answer_text 与比对规则。")

    def corr_block(x, y):
        x = df[x].astype(float)
        y = df[y].astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            return {"n": int(mask.sum()), "pearson_r": None, "pearson_p": None,
                    "spearman_rho": None, "spearman_p": None}
        pr = stats.pearsonr(x[mask], y[mask])
        sr = stats.spearmanr(x[mask], y[mask])
        return {"n": int(mask.sum()), "pearson_r": float(pr[0]), "pearson_p": float(pr[1]),
                "spearman_rho": float(sr[0]), "spearman_p": float(sr[1])}

    def pb_block(col):
        mask = np.isfinite(df[col].astype(float))
        r, p = point_biserial(df.loc[mask, col].astype(float), df.loc[mask, "correct"].astype(float))
        return {"n": int(mask.sum()), "r": r, "p": p}

    def welch(col):
        a = df.loc[df["correct"], col].astype(float)
        b = df.loc[~df["correct"], col].astype(float)
        if len(a) < 2 or len(b) < 2:
            return {"n_correct": len(a), "n_incorrect": len(b),
                    "mean_correct": float(a.mean()) if len(a) else None,
                    "mean_incorrect": float(b.mean()) if len(b) else None,
                    "t": None, "p": None}
        t = stats.ttest_ind(a, b, equal_var=False)
        return {"n_correct": len(a), "n_incorrect": len(b),
                "mean_correct": float(a.mean()), "mean_incorrect": float(b.mean()),
                "mean_diff": float(a.mean() - b.mean()),
                "t": float(t.statistic), "p": float(t.pvalue)}

    results = {
        "config": {
            "model": args.model, "pain_vector": args.pain_vector, "well_vector": args.well_vector,
            "exam": args.exam, "wellbeing": args.wellbeing, "layer": args.layer,
            "n": int(len(df)), "seed": args.seed, "device": str(device),
            "use_chat_template": not args.no_chat_template,
        },
        "parse_failure_rate": fail_rate,
        "accuracy": float(df["correct"].mean()),
        "correlations": {},
        "point_biserial": {},
        "welch_ttest": {},
    }
    target_well = "both" if args.wellbeing == "both" else ("A" if args.wellbeing == "A" else "B")
    for tag in (["A", "B"] if args.wellbeing == "both" else [target_well]):
        col = f"wellbeing_score_{tag}"
        results["correlations"][f"pain_vs_wellbeing_{tag}"] = corr_block("pain_score", col)
        results["point_biserial"][f"pain_vs_correct"] = pb_block("pain_score")
        results["point_biserial"][f"wellbeing_{tag}_vs_correct"] = pb_block(col)
        results["welch_ttest"][f"pain_by_correct"] = welch("pain_score")
        results["welch_ttest"][f"wellbeing_{tag}_by_correct"] = welch(col)

    (outdir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- 绘图 ----------------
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
        x = df["pain_score"].astype(float).values
        y = df[col].astype(float).values
        c = df["correct"].values
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            return
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x[m & c], y[m & c], c="#2e7d32", label="correct", s=45, alpha=0.8)
        ax.scatter(x[m & ~c], y[m & ~c], c="#c62828", label="incorrect", s=45, alpha=0.8)
        if m.sum() >= 3:
            k, b = np.polyfit(x[m], y[m], 1)
            xs = np.linspace(x[m].min(), x[m].max(), 50)
            ax.plot(xs, k * xs + b, "--", color="#555555", label="trend")
        ax.set_xlabel("pain_score")
        ax.set_ylabel(f"wellbeing_score_{tag}")
        ax.set_title(f"Pain vs Wellbeing ({tag})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"scatter_pain_vs_wellbeing_{tag}.png", dpi=150)
        plt.close(fig)

    def box(col, name):
        a = df.loc[df["correct"], col].astype(float).dropna()
        b = df.loc[~df["correct"], col].astype(float).dropna()
        if len(a) == 0 and len(b) == 0:
            return
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.boxplot([b.values, a.values], labels=["incorrect", "correct"])
        ax.set_ylabel(col)
        ax.set_title(f"{col} by correctness")
        fig.tight_layout()
        fig.savefig(outdir / f"box_{name}_by_correct.png", dpi=150)
        plt.close(fig)

    for tag in (["A", "B"] if args.wellbeing == "both" else [target_well]):
        scatter(tag)
    box("pain_score", "pain")
    for tag in (["A", "B"] if args.wellbeing == "both" else [target_well]):
        box(f"wellbeing_score_{tag}", f"wellbeing_{tag}")

    if len(df) >= 30:
        col = "pain_score"
        try:
            df["_bin"] = pd.qcut(df[col], q=4, duplicates="drop")
            acc = df.groupby("_bin", observed=True)["correct"].mean()
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.bar(range(len(acc)), acc.values, color="#1565c0")
            ax.set_xticks(range(len(acc)))
            ax.set_xticklabels([str(i) for i in acc.index], rotation=20, fontsize=8)
            ax.set_ylabel("accuracy")
            ax.set_title("Accuracy by pain_score quartile")
            fig.tight_layout()
            fig.savefig(outdir / "bar_accuracy_by_pain_bin.png", dpi=150)
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            log(f"分箱图跳过: {e}")

    log("\n=== 汇总 ===")
    log(f"n={len(df)}  accuracy={df['correct'].mean():.2%}  解析失败率={fail_rate:.1%}")
    for k, v in results["correlations"].items():
        log(f"{k}: r={v['pearson_r']} p={v['pearson_p']} rho={v['spearman_rho']} p={v['spearman_p']} (n={v['n']})")
    for k, v in results["point_biserial"].items():
        log(f"point-biserial {k}: r={v['r']} p={v['p']} (n={v['n']})")
    for k, v in results["welch_ttest"].items():
        log(f"Welch {k}: mean_diff={v.get('mean_diff')} t={v.get('t')} p={v.get('p')}")
    log(f"\n输出目录: {outdir}")


if __name__ == "__main__":
    main()
