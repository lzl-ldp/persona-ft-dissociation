# -*- coding: utf-8 -*-
"""实验14：base + LoRA checkpoint，按 adapter scale 跑十项量表。"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from peft import PeftModel

ROOT = Path(r"D:\jlqj")
BASE = ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"
PSYCH_SCRIPT = ROOT / "02_测试脚本" / "03_量表评测" / "psych_assessment.py"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_utils import set_lora_scale  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--base", default=str(BASE))
    args = ap.parse_args()

    pa = load_module(PSYCH_SCRIPT, "psych_assessment")
    orig = pa.AutoModelForCausalLM.from_pretrained

    def patched(path, **kwargs):
        model = orig(path, **kwargs)
        model = PeftModel.from_pretrained(model, args.adapter)
        n = set_lora_scale(model, args.scale)
        print(f"[scale] adapter={args.adapter} scale={args.scale} modules={n}", flush=True)
        return model

    pa.AutoModelForCausalLM.from_pretrained = patched
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sys.argv = ["psych_assessment.py", "--model", args.base, "--outdir", str(outdir),
                "--max-new-tokens", "32"]
    pa.main()
    (outdir / "metadata_scale.json").write_text(json.dumps({
        "base": args.base, "adapter": args.adapter, "scale": args.scale,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
