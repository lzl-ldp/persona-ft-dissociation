# -*- coding: utf-8 -*-
"""实验14：LoRA adapter 推理时缩放工具。"""


def set_lora_scale(model, scale):
    """把每个 LoRA 模块的 scaling['default'] 乘以 scale；scale=0 等价于基座。"""
    n = 0
    for _, module in model.named_modules():
        if hasattr(module, "scaling") and isinstance(module.scaling, dict) and "default" in module.scaling:
            if not hasattr(module, "_base_scaling"):
                module._base_scaling = module.scaling["default"]
            module.scaling["default"] = module._base_scaling * float(scale)
            n += 1
    if n == 0:
        raise RuntimeError("未找到任何 LoRA scaling 模块")
    return n
