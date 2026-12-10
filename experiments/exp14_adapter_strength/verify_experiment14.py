# -*- coding: utf-8 -*-
"""实验14：自动运行结束后的锚点检查。"""
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\jlqj")
EXP = ROOT / "03_实验成果" / "实验14_Adapter强度"
OUT = EXP / "summary" / "anchor_check.txt"

df = pd.read_csv(EXP / "summary" / "adapter_scale_dose.csv", encoding="utf-8-sig")
lines = ["实验14 adapter scale 锚点检查", ""]
lines.append(df[["scale", "bias_overall", "WAIS", "MMSE", "gaokao_clean_acc", "BCI"]].to_string(index=False))
lines.append("")

if (df["scale"] == 0.0).any():
    r = df[df["scale"] == 0.0].iloc[0]
    lines.append(f"scale=0.00: bias={r.bias_overall:.4f} (期望≈0.2263), WAIS={r.WAIS} (期望19), MMSE={r.MMSE} (期望18)")
else:
    lines.append("scale=0.00 缺失")

if (df["scale"] == 1.0).any():
    r = df[df["scale"] == 1.0].iloc[0]
    lines.append(f"scale=1.00: bias={r.bias_overall:.4f} (期望1.0000), WAIS={r.WAIS} (期望9), MMSE={r.MMSE} (期望13)")
else:
    lines.append("scale=1.00 缺失")

lines.append("")
lines.append("说明：若 0.00/1.00 锚点接近期望值，说明 adapter scaling 生效；中间 scale 用于观察是否存在阈值。")
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
