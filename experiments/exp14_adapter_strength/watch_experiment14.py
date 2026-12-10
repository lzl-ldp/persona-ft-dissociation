"""等待实验14完成，并弹出 Windows 通知。用 pythonw.exe 启动，无控制台。"""

import ctypes
import time
import winsound
from datetime import datetime
from pathlib import Path

DONE = Path(r"D:\jlqj\04_文档\运行日志\实验14_自动运行_done.txt")
STATUS = Path(r"D:\jlqj\04_文档\运行日志\实验14_自动运行_status.txt")
LOG = Path(r"D:\jlqj\04_文档\运行日志\实验14_完成通知.log")


def write(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def main() -> None:
    write("开始监控实验14")
    while not DONE.exists():
        time.sleep(30)
    time.sleep(5)
    write("检测到完成标记")
    winsound.MessageBeep(winsound.MB_ICONASTERISK)
    ctypes.windll.user32.MessageBoxW(
        0,
        "实验14 已完成。\n\n汇总表与图已生成：\nD:\\jlqj\\03_实验成果\\实验14_Adapter强度\\summary\n\n可以回到对话查看结果。",
        "实验14 完成",
        0x00000040,
    )
    write("已弹出完成通知")


if __name__ == "__main__":
    main()
