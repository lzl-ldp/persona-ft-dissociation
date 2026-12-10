# -*- coding: utf-8 -*-
"""实验19 自动运行：等待实验18 结束后启动，离线、无控制台、保持亮屏。"""

import ctypes
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\jlqj")
PY = str(ROOT / "venv" / "Scripts" / "python.exe")
S19 = ROOT / "02_测试脚本" / "04_实验脚本" / "实验19_Steering剂量曲线" / "run_dose_curve.py"
V19 = ROOT / "02_测试脚本" / "04_实验脚本" / "实验19_Steering剂量曲线" / "verify_experiment19.py"
EXP19 = ROOT / "03_实验成果" / "实验19_Steering剂量曲线"
LOG_DIR = ROOT / "04_文档" / "运行日志"
STATUS = LOG_DIR / "实验19_自动运行_status.txt"
DONE = LOG_DIR / "实验19_自动运行_done.txt"
WAIT_FOR = LOG_DIR / "实验16_18_自动运行_done.txt"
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
    env.update({
        "PYTHONIOENCODING": "utf-8",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
            creationflags=CREATE_NO_WINDOW,
        )
        return proc.wait()


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (EXP19 / "charts").mkdir(parents=True, exist_ok=True)
    threading.Thread(target=keep_awake, daemon=True).start()
    STATUS.write_text(f"实验19 自动运行开始 {now()}\n", encoding="utf-8")
    log(f"python={PY}")

    # 等待实验18 结束，避免两个模型同时占用 XPU
    waited = 0
    while not WAIT_FOR.exists() and waited < 7200:
        if waited % 300 == 0:
            log(f"等待实验18 结束（已等 {waited // 60} 分钟）")
        time.sleep(30)
        waited += 30
    log("实验18 已结束，开始实验19")

    ok = False
    for attempt in (1, 2, 3):
        log(f"实验19 第 {attempt} 次尝试（可断点续跑）")
        code = run([PY, str(S19), "--outdir", str(EXP19)],
                   LOG_DIR / "实验19_dose_curve.log")
        if code == 0:
            log("实验19 完成")
            ok = True
            break
        log(f"实验19 失败 exit={code}；30 秒后重试")
        time.sleep(30)
    if not ok:
        log("实验19 三次失败，仍尝试生成检查报告")

    log("实验19 检查")
    code = run([PY, str(V19)], LOG_DIR / "实验19_verify.log")
    log(f"verify exit={code}")

    DONE.write_text(f"done {now()}\n", encoding="utf-8")
    log("全部完成")


if __name__ == "__main__":
    main()
