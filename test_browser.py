"""Crash-recovery test for the cached Playwright browser."""

import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from search import _playwright, get_healthy_browser  # noqa: E402


def child_pids(pid: int) -> list[int]:
    out = subprocess.run(
        ["pgrep", "-P", str(pid)], capture_output=True, text=True
    )
    return [int(p) for p in out.stdout.split()]


def kill_browser_processes() -> None:
    """SIGKILL the chromium processes under the Playwright driver."""
    killed = 0
    for driver in child_pids(os.getpid()):
        for child in child_pids(driver):
            os.kill(child, signal.SIGKILL)
            killed += 1
    assert killed > 0, "no browser child processes found to kill"


def main() -> None:
    alive = []
    for iteration in range(1, 6):
        browser = get_healthy_browser()
        connected = browser.is_connected()
        alive.append(connected)
        print(f"iteration {iteration}: connected={connected}")
        if iteration == 3:
            print("  killing the browser process...")
            kill_browser_processes()

    assert all(alive[:3]), "browser should be healthy before the kill"
    assert alive[3], "iteration 4 must return a fresh healthy browser"
    assert alive[4], "iteration 5 must stay healthy"
    print("PASS: browser recovered on iteration 4")

    _playwright().stop()


if __name__ == "__main__":
    main()
