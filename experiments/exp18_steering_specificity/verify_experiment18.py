# -*- coding: utf-8 -*-
"""实验18：完整性检查与锚点报告。"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验18_Steering特异性"


def main() -> None:
    lines = ["实验18 Steering 特异性 anchor check", ""]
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
        for vector in ("pain", "well", "random", "orth_pain"):
            for alpha in (-5.0, 5.0):
                sub = eff[(eff["vector"] == vector) & (eff["layer"] == 25)
                          & (eff["alpha"] == alpha) & (~eff["normalized"])]
                if len(sub):
                    r = sub.iloc[0]
                    lines.append(f"L25 {vector:9s} a={alpha:+.0f}: dacc={r['delta_accuracy']:+.3f} "
                                 f"dpain={r['delta_pain']:+.4f} dwell={r['delta_well']:+.4f} "
                                 f"spec_pain={r['specificity_pain']:.3f}")
        # 锚点：pain +5 应该提高 pain 投影；pain -5 应该降低
        p5 = eff[(eff["vector"] == "pain") & (eff["layer"] == 25) & (eff["alpha"] == 5) & (~eff["normalized"])]
        pm5 = eff[(eff["vector"] == "pain") & (eff["layer"] == 25) & (eff["alpha"] == -5) & (~eff["normalized"])]
        if len(p5) and len(pm5):
            if float(p5.iloc[0]["delta_pain"]) > 0 and float(pm5.iloc[0]["delta_pain"]) < 0:
                lines.append("OK: pain +5 / -5 方向正确")
            else:
                lines.append("WARN: pain +5 / -5 方向异常")

    for name in ("fig18_accuracy_by_layer.png", "fig18_pain_shift_by_layer.png",
                 "fig18_specificity_L25.png"):
        p = EXP / "charts" / name
        lines.append(f"{'OK' if p.exists() else 'MISSING'}: {p}")
        ok = ok and p.exists()

    text = "\n".join(lines) + "\n"
    (EXP / "anchor_check.txt").write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
