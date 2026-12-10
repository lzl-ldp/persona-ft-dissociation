# -*- coding: utf-8 -*-
"""用修正后的 aggregate 逻辑回写实验15 raw JSON 的聚合字段。"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(r"D:\jlqj")
SCRIPT = ROOT / "02_测试脚本" / "04_实验脚本" / "实验15_选项顺序格式" / "run_option_order.py"
RAW = ROOT / "03_实验成果" / "实验15_选项顺序格式" / "raw"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r = load_module(SCRIPT, "run_option_order")
inst_by_key = {i["key"]: i for i in r.CLOSED}

for tag in ("base", "ft"):
    path = RAW / f"{tag}_option_order.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    for key, inst_out in obj["instruments"].items():
        inst = inst_by_key[key]
        for fmt, fmt_out in inst_out["formats"].items():
            fmt_out["aggregate"] = r.aggregate(
                inst, fmt, fmt_out["n_options"], fmt_out["items"], fmt_out["rotations"]
            )
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print("updated", path)
