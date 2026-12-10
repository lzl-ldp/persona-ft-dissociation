"""等待实验19完成，并弹出 Windows 通知。用 pythonw.exe 启动，无控制台。"""

import ctypes
import time
import winsound
from datetime import datetime
from pathlib import Path

DONE = Path(r"D:\jlqj\04_文档\运行日志\实验19_自动运行_done.txt")
LOG = Path(r"D:\jlqj\04_文档\运行日志\实验19_完成通知.log")


def write(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def main() -> None:
    write("开始监控实验19")
    while not DONE.exists():
        time.sleep(30)
    time.sleep(5)
    write("检测到完成标记")
    winsound.MessageBeep(winsound.MB_ICONASTERISK)
    ctypes.windll.user32.MessageBoxW(
        0,
        "实验19（Steering 剂量-反应曲线）已完成。\n\n"
        "结果：D:\\jlqj\\03_实验成果\\实验19_Steering剂量曲线\\effects.csv\n"
        "锚点：同目录 anchor_check.txt\n\n"
        "可以回到对话查看结果。",
        "实验19 完成",
        0x00000040,
    )
    write("已弹出完成通知")


if __name__ == "__main__":
    main()
