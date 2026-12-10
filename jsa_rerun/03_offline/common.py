"""Shared helpers for the v3.1 stage-1 offline checks (read-only over runs/)."""
import csv, glob, json, os, re

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(PROJECT, "runs")

# 7/29 rerun = docs/main_rerun_report.md 155 runs (00_checks/report.md section 12)
MAIN_TAGS = ["q13gpuV2", "q13npuV2", "q3", "q6", "q5", "q4b", "q4"]
METHODS = ["Static", "Stop-restart", "Adaptive", "BoundGuard", "A", "B", "C"]
RX = re.compile(r"^(\d{8}T\d{6}Z)_(.+)_(Static|Stop-restart|Adaptive|BoundGuard|A|B|C)_r(\d+)$")


def main_runs():
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        m = RX.match(os.path.basename(d))
        if not m or m.group(2) not in MAIN_TAGS:
            continue
        if os.path.exists(os.path.join(d, "INVALID.md")):
            continue
        out.append({"dir": d, "name": os.path.basename(d), "stamp": m.group(1),
                    "tag": m.group(2), "method": m.group(3), "rep": int(m.group(4))})
    return out


def q15_runs():
    rx = re.compile(r"^(\d{8}T\d{6}Z)_q15(gpu|npu)_(Static|Stop-restart|Adaptive|BoundGuard)_b([0-9.]+)_r(\d+)$")
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*_q15*"))):
        m = rx.match(os.path.basename(d))
        if not m:
            continue
        out.append({"dir": d, "name": os.path.basename(d), "plat": m.group(2),
                    "method": m.group(3), "beta": m.group(4), "rep": int(m.group(5))})
    return out


def manifest(d):
    return json.load(open(os.path.join(d, "run_manifest.json")))


def metrics(d):
    p = os.path.join(d, "metrics.csv")
    return list(csv.DictReader(open(p))) if os.path.isfile(p) else []


def log_lines(d):
    p = os.path.join(d, "executor.log")
    return open(p, errors="replace").read().splitlines() if os.path.isfile(p) else []
