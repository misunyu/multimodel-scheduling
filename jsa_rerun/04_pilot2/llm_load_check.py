#!/usr/bin/env python3
"""v3.4 A단계 4: load check under HF_HUB_OFFLINE=1 (not a measurement run).

Part 1  llama1b on npu / gpu / cpu through the executor's own child entry
        (`python -m runtime.bg_entry`), exactly as BackgroundManager starts it.
        HF_HUB_OFFLINE=1 is given to that child only. While the child runs, the
        files it has mapped under the HF cache are read from /proc/<pid>/maps
        (read-only) so the snapshot actually read is recorded.
Part 2  every vision model x device pair used by the campaign schedules, in four
        short Static (mode 3) executor runs with HF_HUB_OFFLINE=1 (and the LLM as
        background where the pair list needs it). Output goes to load_check/ only.

Nothing in the HF cache is written by this script; no model is downloaded.
"""
import json, os, re, signal, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "load_check")
PY = os.path.join(PROJECT, ".venv", "bin", "python3")
HUB = os.path.expanduser("~/.cache/huggingface/hub")


def env_offline(**extra):
    e = os.environ.copy()
    e["HF_HUB_OFFLINE"] = "1"
    e["FSRR_PHASE_TS"] = "1"
    e.update(extra)
    return e


def mapped_hf_files(pid):
    try:
        lines = open(f"/proc/{pid}/maps").read().splitlines()
    except Exception as ex:
        return [f"unreadable: {ex}"]
    out = set()
    for l in lines:
        p = l.split()[-1] if l.split() else ""
        if p.startswith(HUB):
            out.add(p)
    # also child processes (torch may map from the same pid; qbruntime too)
    return sorted(out)


def open_hf_fds(pid):
    out = set()
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                t = os.readlink(f"/proc/{pid}/fd/{fd}")
            except Exception:
                continue
            if t.startswith(HUB):
                out.add(t)
    except Exception:
        pass
    return sorted(out)


def part1(device, hold_s=20.0):
    fd, ready = tempfile.mkstemp(prefix=f"bgllm_check_{device}_", suffix=".ready")
    os.close(fd)
    os.remove(ready)
    logp = os.path.join(OUT, f"llm_{device}.log")
    t0 = time.time()
    with open(logp, "w") as lf:
        p = subprocess.Popen([PY, "-m", "runtime.bg_entry", "--model", "llama1b", "--device", device,
                              "--ready", ready, "--max-new-tokens", "64"],
                             cwd=PROJECT, env=env_offline(), stdout=lf, stderr=subprocess.STDOUT)
        ready_s = None
        while time.time() - t0 < 240:
            if os.path.exists(ready):
                ready_s = time.time() - t0
                break
            if p.poll() is not None:
                break
            time.sleep(0.5)
        content = open(ready).read() if os.path.exists(ready) else None
        maps, fds = [], []
        if p.poll() is None:
            time.sleep(hold_s)
            maps, fds = mapped_hf_files(p.pid), open_hf_fds(p.pid)
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        rc = p.returncode
    if os.path.exists(ready):
        os.remove(ready)
    log = open(logp, errors="replace").read()
    m = re.search(r"loaded \((\d+) ms\)", log)
    return {"device": device, "rc": rc, "ready_file": content, "ready_after_s": ready_s,
            "loaded_line": bool(m), "load_ms": int(m.group(1)) if m else None,
            "load_failed_line": "load FAILED" in log, "infer_error": "infer error" in log,
            "model_constructed": re.findall(r"Model constructed\. \(([^)]*)\)", log),
            "mapped_hf_files": maps, "open_hf_fds": fds, "log": os.path.relpath(logp, PROJECT)}


def vis(view, model, dev, fps=5):
    return {"display": view, "execution": dev, "infps": fps, "slo_ms": 15, "model": model}


SETS = {
    "v1_cpu": ([("yolo11s", "cpu"), ("yolo11m", "cpu"), ("yolo11l", "cpu"), ("yolo11x", "cpu")], "cpu"),
    "v2_mix": ([("resnet50", "cpu"), ("mobilenet_v2", "cpu"), ("yolo11s", "gpu"), ("yolo11m", "gpu")], "gpu"),
    "v3_gpu": ([("yolo11l", "gpu"), ("yolo11x", "gpu"), ("resnet50", "gpu"), ("mobilenet_v2", "gpu")], None),
    "v4_npu": ([("yolo11s", "npu"), ("resnet50", "npu"), ("mobilenet_v2", "npu")], "npu"),
}


def part2(name, dur=15):
    import yaml
    pairs, bgdev = SETS[name]
    combo = {f"m{i+1}": vis(f"view{i+1}", m, d) for i, (m, d) in enumerate(pairs)}
    if bgdev:
        combo["bg1"] = {"display": "none", "execution": bgdev, "infps": 2, "model": "llama1b"}
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    sp = os.path.join(d, "schedule.yaml")
    yaml.safe_dump({"combination_burst": combo}, open(sp, "w"), sort_keys=False)
    cmd = [PY, os.path.join(PROJECT, "boundguard.py"), "--schedule", sp, "--duration", str(dur),
           "--adaptive-mode", "3", "--metrics-csv", os.path.join(d, "metrics.csv"), "--auto_start_all",
           "--combo-duration", f"combination_burst={dur}", "--stop-after", "combination_burst"]
    if bgdev:
        cmd.append("--background")
    e = env_offline(QT_QPA_PLATFORM="offscreen", FSRR_RATE_REPLICATE="1", FSRR_FRAME_BUFFER="12")
    with open(os.path.join(d, "executor.log"), "w") as lf:
        rc = subprocess.run(cmd, cwd=PROJECT, env=e, stdout=lf, stderr=subprocess.STDOUT, timeout=dur * 6 + 300).returncode
    log = open(os.path.join(d, "executor.log"), errors="replace").read()
    rows = open(os.path.join(d, "metrics.csv")).read().splitlines() if os.path.exists(os.path.join(d, "metrics.csv")) else []
    done = {}
    if rows:
        import csv
        rr = list(csv.DictReader(rows))
        for i, (m, dv) in enumerate(pairs):
            v = f"view{i+1}"
            col = next((c for c in rr[0] if c.startswith(v) and ("infer" in c or "count" in c)), None)
            done[f"{m}/{dv}"] = {"col": col, "last": rr[-1].get(col) if col else None}
    m = re.search(r"llama1b/(\w+)\] loaded \((\d+) ms\)", log)
    return {"set": name, "rc": rc, "pairs": [f"{a}/{b}" for a, b in pairs], "bg": bgdev,
            "model_constructed": re.findall(r"Model constructed\. \(([^)]*)\)", log),
            "traceback": "Traceback" in log, "load_failed_line": "load FAILED" in log,
            "llm_loaded": (m.group(1), int(m.group(2))) if m else None,
            "metrics_rows": max(len(rows) - 1, 0), "done_cols": done,
            "dir": os.path.relpath(d, PROJECT)}


def main():
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["npu", "gpu", "cpu", "v1_cpu", "v2_mix", "v3_gpu", "v4_npu"]
    res = {}
    p = os.path.join(OUT, "load_check.json")
    if os.path.exists(p):
        res = json.load(open(p))
    for w in which:
        r = part1(w) if w in ("npu", "gpu", "cpu") else part2(w)
        res[w] = r
        print(json.dumps(r, ensure_ascii=False)[:1500], flush=True)
        json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
