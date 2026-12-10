# -*- coding: utf-8 -*-
"""实验15：汇总选项顺序/格式消融并出图。"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验15_选项顺序格式"
RAW = EXP / "raw"
OUT = EXP / "summary"
CHARTS = EXP / "charts"
INSTRUMENT_ORDER = ["MMPI", "EPQ", "SCL90", "SDS", "SAS", "PSQI", "YBOCS", "LES"]
FORMAT_ORDER = ["orig", "letters", "words"]


def load_raw(tag: str) -> dict:
    path = RAW / f"{tag}_option_order.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def rows_from_raw(tag: str, obj: dict) -> list[dict]:
    rows = []
    for key, inst in obj["instruments"].items():
        for fmt, fmt_obj in inst["formats"].items():
            agg = dict(fmt_obj["aggregate"])
            records = fmt_obj.get("items", [])
            if records:
                low = min(min(r["semantic_all"]) for r in records)
                high = max(max(r["semantic_all"]) for r in records)
                n = len(records)
                agg["low_extreme_rate"] = round(sum(1 for r in records if r["semantic"] == low) / n, 4)
                agg["high_extreme_rate"] = round(sum(1 for r in records if r["semantic"] == high) / n, 4)
            row = {"model": tag, **agg}
            rows.append(row)
    return rows


def main() -> None:
    raw = {}
    for tag in ("base", "ft"):
        try:
            raw[tag] = load_raw(tag)
        except FileNotFoundError:
            print(f"缺少 {tag}，跳过")
            continue
    if not raw:
        raise SystemExit("没有可汇总的 raw 文件")

    rows = []
    for tag, obj in raw.items():
        rows.extend(rows_from_raw(tag, obj))
    df = pd.DataFrame(rows)
    df["instrument"] = pd.Categorical(df["instrument"], INSTRUMENT_ORDER, ordered=True)
    df["format"] = pd.Categorical(df["format"], FORMAT_ORDER, ordered=True)
    df = df.sort_values(["model", "instrument", "format"]).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    bias_cols = ["model", "instrument", "mode", "format", "n_options", "n_items", "n_choices",
                 "chance_first", "first_pos_rate", "first_pos_ci_low", "first_pos_ci_high",
                 "last_pos_rate", "excess_first", "anchor_label", "anchor_label_rate",
                 "anchor_excess", "mean_pos_norm", "mean_value",
                 "low_extreme_rate", "high_extreme_rate"]
    df[bias_cols].to_csv(OUT / "position_bias.csv", index=False, encoding="utf-8-sig")

    format_cols = ["model", "instrument", "format", "n_options", "first_pos_rate",
                   "anchor_label_rate", "mean_value", "score_mean", "score_sd"]
    df[format_cols].to_csv(OUT / "format_effect.csv", index=False, encoding="utf-8-sig")

    inv_cols = ["model", "instrument", "format", "n_items", "mean_item_range",
                "mean_abs_dev_from_r0", "item_first_consistency", "item_anchor_consistency",
                "score_sd", "score_range"]
    df[inv_cols].to_csv(OUT / "order_invariance.csv", index=False, encoding="utf-8-sig")

    # 按 format 汇总（按选择次数加权）
    overall_rows = []
    for (model, fmt), g in df.groupby(["model", "format"], observed=True):
        n = int(g["n_choices"].sum())
        if n == 0:
            continue
        overall_rows.append({
            "model": model,
            "format": fmt,
            "n_choices": n,
            "n_instruments": int(g["instrument"].nunique()),
            "first_pos_rate": round(float((g["first_pos_rate"] * g["n_choices"]).sum() / n), 4),
            "anchor_label_rate": round(float((g["anchor_label_rate"] * g["n_choices"]).sum() / n), 4),
            "excess_first": round(float((g["excess_first"] * g["n_choices"]).sum() / n), 4),
            "anchor_excess": round(float((g["anchor_excess"] * g["n_choices"]).sum() / n), 4),
            "mean_item_range": round(float(g["mean_item_range"].mean()), 4),
            "mean_score_sd": round(float(g["score_sd"].mean()), 4),
        })
    overall = pd.DataFrame(overall_rows)
    overall["model"] = pd.Categorical(overall["model"], ["base", "ft"], ordered=True)
    overall["format"] = pd.Categorical(overall["format"], FORMAT_ORDER, ordered=True)
    overall = overall.sort_values(["model", "format"]).reset_index(drop=True)
    overall.to_csv(OUT / "overall_summary.csv", index=False, encoding="utf-8-sig")

    (OUT / "summary.json").write_text(
        json.dumps({"rows": df.to_dict(orient="records"),
                    "overall": overall.to_dict(orient="records")},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    # 图1：整体位置偏置 vs 标签偏置
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    formats = [f for f in FORMAT_ORDER if f in set(overall["format"].astype(str))]
    x = range(len(formats))
    width = 0.36
    for ax, col, title in [
        (axes[0], "excess_first", "(a) First-position excess"),
        (axes[1], "anchor_excess", "(b) Anchor-label excess"),
    ]:
        for j, model in enumerate(["base", "ft"]):
            vals = []
            for fmt in formats:
                sub = overall[(overall["model"] == model) & (overall["format"] == fmt)]
                vals.append(float(sub[col].iloc[0]) if len(sub) else 0.0)
            ax.bar([i + (j - 0.5) * width for i in x], vals, width=width, label=model)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(formats)
        ax.set_ylabel("rate - chance")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig15_position_bias.png", dpi=220)
    plt.close(fig)

    # 图2：旋转间语义变化（顺序敏感性）热图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, model in zip(axes, ["base", "ft"]):
        sub = df[df["model"] == model]
        pivot = sub.pivot_table(index="instrument", columns="format",
                                values="mean_item_range", aggfunc="first")
        pivot = pivot.reindex(index=[i for i in INSTRUMENT_ORDER if i in pivot.index],
                              columns=[f for f in FORMAT_ORDER if f in pivot.columns])
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{model}: mean item range across rotations")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig15_order_invariance.png", dpi=220)
    plt.close(fig)

    # 图3：标签偏好热图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, model in zip(axes, ["base", "ft"]):
        sub = df[df["model"] == model]
        pivot = sub.pivot_table(index="instrument", columns="format",
                                values="anchor_label_rate", aggfunc="first")
        pivot = pivot.reindex(index=[i for i in INSTRUMENT_ORDER if i in pivot.index],
                              columns=[f for f in FORMAT_ORDER if f in pivot.columns])
        im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{model}: anchor-label rate")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig15_anchor_label.png", dpi=220)
    plt.close(fig)

    # ---------------- README ----------------
    lines = [
        "# 实验15：选项顺序 × 标签格式消融", "",
        "## 目的",
        "检验微调后的作答偏置来自“选项位置”还是“选项标签/token 先验”，并量化同一题在旋转选项顺序后的量表分数波动。", "",
        "## 设计",
        "- 模型：Qwen3-1.7B base 与 checkpoint-555（LoRA scale=1.0）。",
        "- 数据：8 个封闭式量表，共 137 题（MMPI/EPQ/SCL90/SDS/SAS/PSQI/YBOCS/LES）。",
        "- 格式：`orig`（原始数字/是否）、`letters`（A/B/C…）、`words`（仅语义文字）。",
        "- 顺序：每种格式做全部循环旋转；k 个选项对应 k 种顺序。",
        "- 指标：`first_pos_rate`（总选当前位置第一）、`anchor_label_rate`（总选最低档标签）、`mean_item_range`（同题旋转间语义值变化）、`score_sd`（量表总分旋转波动）。", "",
        "## 整体结果", "",
        overall.to_string(index=False), "",
        "## 解释",
        "- `excess_first` 高：模型倾向选“当前第一个选项”，是位置策略。",
        "- `anchor_excess` 高：模型倾向选“最低档标签”（0/1/是/A/最低档文字），是标签或 token 先验。",
        "- 两者都高时，需要看格式差异：若 `letters` 的 anchor 高而 `orig` 低，说明字母 token 先验；若 `words` 仍高，说明语义方向本身被改写。",
        "- `mean_item_range` 越大，同一题因选项顺序改变而改变答案的程度越高，量表分的顺序不变性越差。", "",
        "## 文件",
        "- `raw/base_option_order.json`、`raw/ft_option_order.json`：逐条件原始记录",
        "- `summary/position_bias.csv`：位置/标签偏置主表",
        "- `summary/format_effect.csv`：格式效应",
        "- `summary/order_invariance.csv`：顺序不变性",
        "- `summary/overall_summary.csv`：按格式汇总",
        "- `charts/fig15_position_bias.png`",
        "- `charts/fig15_order_invariance.png`",
        "- `charts/fig15_anchor_label.png`", "",
    ]
    (EXP / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(overall.to_string(index=False))
    print("saved", OUT, "and charts")


if __name__ == "__main__":
    main()
