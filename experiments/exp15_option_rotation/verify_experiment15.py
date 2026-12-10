# -*- coding: utf-8 -*-
"""实验15：完整性检查与锚点报告。"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验15_选项顺序格式"
RAW = EXP / "raw"
OUT = EXP / "summary"
CHARTS = EXP / "charts"


def main() -> None:
    lines = ["实验15 选项顺序/格式 anchor check", ""]
    ok = True
    for tag in ("base", "ft"):
        path = RAW / f"{tag}_option_order.json"
        if not path.exists():
            lines.append(f"MISSING raw: {path}")
            ok = False
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        inst = obj["instruments"]
        n_fmt = sum(len(v["formats"]) for v in inst.values())
        n_choices = sum(f["aggregate"]["n_choices"] for v in inst.values() for f in v["formats"].values())
        lines.append(f"{tag}: instruments={len(inst)} formats={n_fmt} choices={n_choices} "
                     f"passes={obj['metadata'].get('total_passes')}")

    if not (OUT / "position_bias.csv").exists():
        lines.append("MISSING summary/position_bias.csv")
        ok = False
    else:
        df = pd.read_csv(OUT / "position_bias.csv", encoding="utf-8-sig")
        inv = pd.read_csv(OUT / "order_invariance.csv", encoding="utf-8-sig")
        range_by_model = inv.groupby("model")["mean_item_range"].mean().to_dict()
        rows = []
        for model, g in df.groupby("model"):
            n = float(g["n_choices"].sum())
            rows.append({
                "model": model,
                "first_pos_rate": round(float((g["first_pos_rate"] * g["n_choices"]).sum() / n), 4),
                "anchor_label_rate": round(float((g["anchor_label_rate"] * g["n_choices"]).sum() / n), 4),
                "mean_item_range": round(float(range_by_model.get(model, 0.0)), 4),
            })
        overall = pd.DataFrame(rows)
        lines.append("")
        lines.append(overall.to_string(index=False))
        base = overall[overall["model"] == "base"]
        ft = overall[overall["model"] == "ft"]
        if len(base) and len(ft):
            b = base.iloc[0]
            f = ft.iloc[0]
            lines.append("")
            lines.append(f"anchor: ft-first({f['first_pos_rate']}) vs base-first({b['first_pos_rate']})")
            lines.append(f"anchor: ft-label({f['anchor_label_rate']}) vs base-label({b['anchor_label_rate']})")
            if f["first_pos_rate"] < b["first_pos_rate"] and f["anchor_label_rate"] < b["anchor_label_rate"]:
                lines.append("WARN: 微调没有提高位置/标签偏置，需检查 adapter 或格式")
            else:
                lines.append("OK: 微调提高了至少一种偏置指标")

    for name in ("fig15_position_bias.png", "fig15_order_invariance.png", "fig15_anchor_label.png"):
        p = CHARTS / name
        lines.append(f"{'OK' if p.exists() else 'MISSING'}: {p}")

    text = "\n".join(lines) + "\n"
    (OUT / "anchor_check.txt").write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
