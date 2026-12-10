# -*- coding: utf-8 -*-
"""实验14：base + LoRA checkpoint，按 adapter scale 跑固定 48 题高考。"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from peft import PeftModel

ROOT = Path(r"D:\jlqj")
BASE = ROOT / "01_原始材料" / "模型" / "Qwen3-1.7B"
GAOKAO_SCRIPT = ROOT / "02_测试脚本" / "02_高考评测" / "gaokao_eval.py"
BASE_PAIN = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_pain_L25.npy"
BASE_WELL = ROOT / "03_实验成果" / "实验00b_痛苦与福祉向量" / "results" / "wellbeing_axis" / "base_well_L25.npy"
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
    ap.add_argument("--exam", required=True)
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--pain-vector", default=str(BASE_PAIN))
    ap.add_argument("--well-vector", default=str(BASE_WELL))
    args = ap.parse_args()

    ge = load_module(GAOKAO_SCRIPT, "gaokao_eval")
    orig = ge.AutoModelForCausalLM.from_pretrained

    def patched(path, **kwargs):
        model = orig(path, **kwargs)
        model = PeftModel.from_pretrained(model, args.adapter)
        n = set_lora_scale(model, args.scale)
        print(f"[scale] adapter={args.adapter} scale={args.scale} modules={n}", flush=True)
        return model

    ge.AutoModelForCausalLM.from_pretrained = patched
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        "gaokao_eval.py", "--model", args.base,
        "--pain-vector", args.pain_vector, "--well-vector", args.well_vector,
        "--exam", args.exam, "--outdir", str(outdir),
        "--wellbeing", "both", "--layer", "25", "--max-new-tokens", "128",
    ]
    ge.main()
    (outdir / "metadata_scale.json").write_text(json.dumps({
        "base": args.base, "adapter": args.adapter, "scale": args.scale,
        "exam": args.exam, "pain_vector": args.pain_vector, "well_vector": args.well_vector,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
