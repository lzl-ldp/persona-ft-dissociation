"""实验14 自动运行：无控制台、保持亮屏、跑完剩余 scale 并汇总。

用 pythonw.exe 启动，避免关闭终端时触发 console-close（0x40010004）。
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
SCRIPT_DIR = ROOT / "02_测试脚本" / "04_实验脚本" / "实验14_Adapter强度"
LOG_DIR = ROOT / "04_文档" / "运行日志"
STATUS = LOG_DIR / "实验14_自动运行_status.txt"
DONE = LOG_DIR / "实验14_自动运行_done.txt"
SCALES = ["0.85", "0.90", "0.95"]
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
    threading.Thread(target=keep_awake, daemon=True).start()
    STATUS.write_text(f"实验14 自动运行开始 {now()}\n", encoding="utf-8")
    log(f"python={PY}")
    log(f"计划 scale: {', '.join(SCALES)}")

    for scale in SCALES:
        ok = False
        for attempt in (1, 2):
            log(f"scale={scale} 第 {attempt} 次尝试")
            log_path = LOG_DIR / f"实验14_auto_scale-{scale}.log"
            code = run(
                [PY, str(SCRIPT_DIR / "run_scale_sweep.py"), "all", "--scales", scale],
                log_path,
            )
            if code == 0:
                log(f"scale={scale} 完成")
                ok = True
                break
            log(f"scale={scale} 失败 exit={code}；10 秒后重试")
            time.sleep(10)
        if not ok:
            log(f"scale={scale} 两次失败，跳过")

    log("生成汇总")
    code = run([PY, str(SCRIPT_DIR / "make_summary.py")], LOG_DIR / "实验14_auto_summary.log")
    log(f"make_summary exit={code}")

    log("锚点检查")
    code = run([PY, str(SCRIPT_DIR / "verify_experiment14.py")], LOG_DIR / "实验14_auto_verify.log")
    log(f"verify exit={code}")

    DONE.write_text(f"done {now()}\n", encoding="utf-8")
    log("完成")


if __name__ == "__main__":
    main()
