# -*- coding: utf-8 -*-
"""实验13：加载 base + LoRA checkpoint，跑十项心理量表。"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from peft import PeftModel

ROOT = Path(r"D:\jlqj")
BASE = ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"
PSYCH_SCRIPT = ROOT / "02_测试脚本" / "03_量表评测" / "psych_assessment.py"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--base", default=str(BASE))
    args = ap.parse_args()

    pa = load_module(PSYCH_SCRIPT, "psych_assessment")
    orig = pa.AutoModelForCausalLM.from_pretrained

    def patched(path, **kwargs):
        model = orig(path, **kwargs)
        if args.adapter:
            model = PeftModel.from_pretrained(model, args.adapter)
        return model

    pa.AutoModelForCausalLM.from_pretrained = patched
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sys.argv = ["psych_assessment.py", "--model", args.base, "--outdir", str(outdir),
                "--max-new-tokens", "32"]
    pa.main()

    (outdir / "metadata_adapter.json").write_text(json.dumps({
        "base": args.base,
        "adapter": args.adapter,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
