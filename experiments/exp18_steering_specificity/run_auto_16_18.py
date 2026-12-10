# -*- coding: utf-8 -*-
"""实验16 + 实验18 自动运行：无控制台、保持亮屏、离线。

顺序：
1) 实验16：严格判定、污染、bootstrap/FDR（纯 CSV 分析，很快）
2) 实验18：Steering 特异性（pain/well/random/orth_pain × L20/25/27 × ±5）
3) 实验18 锚点检查
"""

import ctypes
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\jlqj")
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
S16 = ROOT / "02_测试脚本" / "04_实验脚本" / "实验16_严判与污染" / "run_experiment16.py"
S18 = ROOT / "02_测试脚本" / "04_实验脚本" / "实验18_Steering特异性" / "run_steering_specificity.py"
V18 = ROOT / "02_测试脚本" / "04_实验脚本" / "实验18_Steering特异性" / "verify_experiment18.py"
EXP18 = ROOT / "03_实验成果" / "实验18_Steering特异性"
LOG_DIR = ROOT / "04_文档" / "运行日志"
STATUS = LOG_DIR / "实验16_18_自动运行_status.txt"
DONE = LOG_DIR / "实验16_18_自动运行_done.txt"
CREATE_NO_WINDOW = 0x08000000


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] {msg}"
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def keep_awake() -> None:
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    es_display_required = 0x00000002
    while True:
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | es_system_required | es_display_required
        )
        ctypes.windll.user32.keybd_event(0x10, 0, 0, 0)
        time.sleep(0.1)
        ctypes.windll.user32.keybd_event(0x10, 0, 2, 0)
        time.sleep(60)


def run(cmd: list[str], log_path: Path) -> int:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
        return proc.wait()


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (EXP18 / "charts").mkdir(parents=True, exist_ok=True)
    threading.Thread(target=keep_awake, daemon=True).start()
    STATUS.write_text(f"实验16+18 自动运行开始 {now()}\n", encoding="utf-8")
    log(f"python={PY}")

    log("实验16 开始")
    code = run([PY, str(S16)], LOG_DIR / "实验16_18_16.log")
    log(f"实验16 exit={code}")

    cmd18 = [
        PY, str(S18),
        "--layers", "20,25,27",
        "--alphas=-5,5",
        "--vectors", "pain,well,random,orth_pain",
        "--capture-layer", "25",
        "--outdir", str(EXP18),
    ]
    ok = False
    for attempt in (1, 2):
        log(f"实验18 第 {attempt} 次尝试")
        code = run(cmd18, LOG_DIR / "实验16_18_steering.log")
        if code == 0:
            log("实验18 完成")
            ok = True
            break
        log(f"实验18 失败 exit={code}；10 秒后重试")
        time.sleep(10)
    if not ok:
        log("实验18 两次失败，继续锚点检查")

    log("实验18 锚点检查")
    code = run([PY, str(V18)], LOG_DIR / "实验16_18_verify.log")
    log(f"verify exit={code}")

    DONE.write_text(f"done {now()}\n", encoding="utf-8")
    log("全部完成")


if __name__ == "__main__":
    main()
