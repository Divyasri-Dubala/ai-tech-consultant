"""One-command launcher for the complete AI Tech Consultant system (Task 1, Task 2, Task 3, and UI)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def main() -> None:
    py = sys.executable
    t1_port = os.getenv("TASK1_PORT", "8001")
    t2_port = os.getenv("TASK2_PORT", "8002")
    t3_port = os.getenv("TASK3_PORT", "8003")
    ui_port = os.getenv("PORT", os.getenv("UI_PORT", "8000"))

    services = [
        ("Task 1 Knowledge Brain", ROOT / "task1-knowledge-brain", ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", t1_port]),
        ("Task 2 Inbox Agent", ROOT / "task2-inbox-agent", ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", t2_port]),
        ("Task 3 Meeting to Scope", ROOT / "task3-meeting-to-scope", ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", t3_port]),
        ("Unified Web UI", ROOT / "ui", ["-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", ui_port]),
    ]

    procs: list[tuple[str, subprocess.Popen]] = []
    print("Starting AI Tech Consultant services...")
    try:
        for name, cwd, args in services:
            proc = subprocess.Popen([py, *args], cwd=str(cwd))
            procs.append((name, proc))
            print(f"  [STARTED] {name} (PID {proc.pid})")

        print(f"\nAll services running!")
        print(f"  Dashboard UI : http://127.0.0.1:{ui_port}")
        print(f"  Task 1 Docs  : http://127.0.0.1:{t1_port}/docs")
        print(f"  Task 2 Docs  : http://127.0.0.1:{t2_port}/docs")
        print(f"  Task 3 Docs  : http://127.0.0.1:{t3_port}/docs")
        print("\nPress Ctrl+C to stop all services.")

        while True:
            for name, proc in procs:
                ret = proc.poll()
                if ret is not None:
                    raise RuntimeError(f"{name} exited unexpectedly with code {ret}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down AI Tech Consultant services...")
    finally:
        for name, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for _name, proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
