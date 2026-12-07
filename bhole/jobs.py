"""Run long training jobs as detached processes so they survive browser/kernel disconnects.

    pid = start(cmd, run_dir, "train")   # no-op (returns old pid) if that job is still running
    status(run_dir, "train")             # {"running", "pid", "tail"}
    wait(run_dir, "train")               # stream new log lines until it exits
"""
import os
import subprocess
import sys
import time

_children = {}  # pid -> Popen for jobs started by this Python process (lets us reap them)


def _paths(run_dir, name):
    os.makedirs(run_dir, exist_ok=True)
    return os.path.join(run_dir, f"{name}.pid"), os.path.join(run_dir, f"{name}.log")


def _alive(pid: int) -> bool:
    if pid in _children:
        return _children[pid].poll() is None
    if sys.platform == "win32":
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a finished-but-unreaped process shows state Z
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def _read_pid(pid_path):
    try:
        with open(pid_path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def start(cmd, run_dir, name) -> int:
    pid_path, log_path = _paths(run_dir, name)
    old = _read_pid(pid_path)
    if old and _alive(old):
        print(f"{name} already running (pid {old}); not starting another")
        return old
    log = open(log_path, "a", encoding="utf-8")
    kw = {"start_new_session": True} if sys.platform != "win32" else {}
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, **kw)
    log.close()
    _children[p.pid] = p
    with open(pid_path, "w") as f:
        f.write(str(p.pid))
    print(f"started {name} (pid {p.pid}); log: {log_path}")
    return p.pid


def status(run_dir, name, lines: int = 20) -> dict:
    pid_path, log_path = _paths(run_dir, name)
    pid = _read_pid(pid_path)
    tail = ""
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-lines:])
    return {"running": bool(pid and _alive(pid)), "pid": pid, "tail": tail}


def wait(run_dir, name, poll: float = 30.0, quiet: bool = False) -> None:
    """Block until the job ends, printing new log lines as they appear (Ctrl-C/stop cell is safe:
    the job keeps running)."""
    _, log_path = _paths(run_dir, name)
    pos = 0
    while True:
        running = status(run_dir, name)["running"]
        if os.path.exists(log_path) and not quiet:
            with open(log_path, encoding="utf-8", errors="replace") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            if chunk:
                print(chunk, end="", flush=True)
        if not running:
            return
        time.sleep(poll)
