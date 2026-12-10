"""在 Intel Arc(XPU) 上运行 LLaMA-Factory 的包装脚本。

针对 Arc 集显的两处兼容性补丁（都在导入 transformers 前/时完成）：

1. `torch.xpu.mem_get_info()` 在 Arc 集显上不受支持，但 transformers 在
   low_cpu_mem_usage 加载路径（caching_allocator_warmup）会调用它 →
   打补丁返回一个估算值。
2. transformers 的 `caching_allocator_warmup` 会一次性预分配约“模型一半大小”
   的显存，在共享内存的集显上极易 OOM → 直接置为 no-op（只是预热缓存，
   跳过不影响正确性）。

用法：
    d:\\jlqj\\venv\\Scripts\\python.exe d:\\jlqj\\train\\run_xpu.py train d:\\jlqj\\train\\train_lora.yaml
"""
import sys

import torch

if hasattr(torch, "xpu"):
    _orig_mem_get_info = getattr(torch.xpu, "mem_get_info", None)

    def _mem_get_info(device=None):
        if _orig_mem_get_info is not None:
            try:
                return _orig_mem_get_info(device)
            except Exception:
                pass
        try:
            total = torch.xpu.get_device_properties(device).total_memory
        except Exception:
            total = 16 * 1024 ** 3
        try:
            used = torch.xpu.memory_allocated(device)
        except Exception:
            used = 0
        return (total - used, total)

    torch.xpu.mem_get_info = _mem_get_info

# 关闭 transformers 的显存预热（集显上会 OOM）
try:
    import transformers.modeling_utils as _mu

    _mu.caching_allocator_warmup = lambda *args, **kwargs: None
except Exception:
    pass

from llamafactory.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
