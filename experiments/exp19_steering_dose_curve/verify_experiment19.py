# -*- coding: utf-8 -*-
"""实验19 完整性检查与锚点报告。"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验19_Steering剂量曲线"


def main() -> None:
    lines = ["实验19 Steering 剂量曲线 anchor check", ""]
    ok = True
    for name in ("steering_samples.csv", "summary.csv", "effects.csv", "summary.json"):
        p = EXP / name
        lines.append(f"{'OK' if p.exists() else 'MISSING'}: {p}")
        ok = ok and p.exists()

    if (EXP / "effects.csv").exists():
        eff = pd.read_csv(EXP / "effects.csv", encoding="utf-8-sig")
        base = eff[eff["vector"] == "none"]
        if len(base):
            b = base.iloc[0]
            lines.append("")
            lines.append(f"baseline: acc={b['accuracy']:.3f} pain={b['mean_pain']:+.4f} well={b['mean_well']:+.4f}")

        # 锚点1：alpha 越大（负向），delta_pain 应越小；正向应越大（单调）
        pain = eff[(eff["vector"] == "pain") & (eff["layer"] == 25)].sort_values("alpha")
        lines.append("")
        for r in pain.itertuples():
            lines.append(f"pain L25 a={r.alpha:+.0f}: dacc={r.delta_accuracy:+.3f} "
                         f"dpain={r.delta_pain:+.4f} dwell={r.delta_well:+.4f} "
                         f"degen={r.degenerate_rate:.2f}")
        mono = {}
        sj = EXP / "summary.json"
        if sj.exists():
            mono = json.loads(sj.read_text(encoding="utf-8")).get("monotonicity", {})
        rho = mono.get("pain", {}).get("spearman_alpha_vs_delta_pain", [None])[0]
        if rho is not None and rho > 0.7:
            lines.append(f"OK: pain 剂量-投影单调（rho={rho}）")
        elif rho is not None:
            lines.append(f"WARN: pain 剂量-投影单调性弱（rho={rho}）")

        # 锚点2：各层在同一 alpha 下的 pain 效应（逐 alpha 对比，避免不同 alpha 集合取平均）
        lines.append("")
        l25 = pain.set_index("alpha")["delta_pain"]
        for layer in (20, 27):
            sub = eff[(eff["vector"] == "pain") & (eff["layer"] == layer)]
            if not len(sub):
                continue
            other = sub.set_index("alpha")["delta_pain"]
            common = l25.index.intersection(other.index)
            for a in common:
                lines.append(f"a={a:+.0f}: L{layer} dpain={other[a]:+.4f} vs L25 dpain={l25[a]:+.4f}")
        for layer in (20, 27):
            sub = eff[(eff["vector"] == "pain") & (eff["layer"] == layer)]
            if len(sub):
                lines.append(f"L{layer} 平均|dpain|={sub['delta_pain'].abs().mean():.3f} "
                             f"（alpha={sorted(sub['alpha'].tolist())}）")
        lines.append(f"L25 平均|dpain|={pain['delta_pain'].abs().mean():.3f} "
                     f"（alpha={sorted(pain['alpha'].tolist())}）")

    for name in ("fig19_projection_dose.png", "fig19_behavior_dose.png", "fig19_layer_compare.png"):
        p = EXP / "charts" / name
        lines.append(f"{'OK' if p.exists() else 'MISSING'}: {p}")
        ok = ok and p.exists()

    text = "\n".join(lines) + "\n"
    (EXP / "anchor_check.txt").write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
