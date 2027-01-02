"""Run each check even when another fails and retain its build diagnostic."""
import subprocess
import sys
from pathlib import Path

request, prompt, canvas = sys.argv[1:]
failed = False
for command in ([request], [prompt, "prompt.jsonl"], [canvas, "canvas.txt"]):
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout, end="")
    if result.returncode:
        failed = True
        print(f"{Path(command[0]).name}: error: exit {result.returncode} "
              f"{result.stderr.strip()}", file=sys.stderr)
sys.exit(int(failed))
