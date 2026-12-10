#!/usr/bin/env python3
"""JSA I4/I5 wrapper around scripts/run_scenario.py.

  * imports scripts/run_scenario.py as a module and redirects only RUNS (the output
    root) in memory -- the script itself is not modified;
  * refuses to start when a TRACKED file has uncommitted changes (v3.1 rule 3), so the
    manifest's repo_commit is the code that ran;
  * after the run, writes <run>/run_env.json (I4).

usage: run_scenario_jsa.py --run-id ID --out-root DIR --method M [--rule TEXT] -- <run_scenario args>
"""
import argparse, glob, hashlib, importlib.util, json, os, platform, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
PKGS = ["onnxruntime-gpu", "onnxruntime", "torch", "transformers", "xgboost", "numpy",
        "PyQt5", "opencv-python-headless", "opencv-python", "psutil", "PyYAML", "pandas",
        "scikit-learn", "qbruntime", "mblt-model-zoo"]


def sh(cmd):
    try:
        return subprocess.check_output(cmd, cwd=PROJECT, stderr=subprocess.STDOUT, timeout=20).decode().strip()
    except Exception as e:
        return f"unavailable: {type(e).__name__}: {e}"


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tracked_dirty():
    out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                  cwd=PROJECT).decode().strip()
    return out


HUB = os.path.expanduser("~/.cache/huggingface/hub")
SHA_CACHE = os.path.join(HERE, "llm_sha256_cache.json")


def _sha_cached(path):
    """sha256 of a cache file; recomputed only when (size, mtime_ns) changed (v3.4 A7)."""
    st = os.stat(path)
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    try:
        cache = json.load(open(SHA_CACHE))
    except Exception:
        cache = {}
    if key in cache:
        return cache[key], "cache(size+mtime)"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    cache[key] = h.hexdigest()
    json.dump(cache, open(SHA_CACHE, "w"), indent=1)
    return cache[key], "computed"


def llm_snapshots():
    """v3.4 A7: for every LLM checkpoint the registry can load, the snapshot the HF cache
    resolves to (refs/<revision or main>) and the sha256 of its model files. Read only."""
    sys.path.insert(0, PROJECT)
    import model_registry as reg
    out = {}
    for name, spec in reg.MODELS.items():
        if spec.get("kind") not in ("llm", "vlm"):
            continue
        for side, rid, rev in (("npu", spec.get("npu_hf"), spec.get("revision")),
                               ("gpu_cpu", spec.get("gpu_hf"), None)):
            if not rid:
                continue
            d = os.path.join(HUB, "models--" + rid.replace("/", "--"))
            ref = rev or "main"
            rec = {"repo": rid, "revision": ref}
            try:
                commit = open(os.path.join(d, "refs", ref)).read().strip()
            except Exception as e:
                rec["commit"] = f"unavailable: {type(e).__name__}"
                out[f"{name}/{side}"] = rec
                continue
            rec["commit"] = commit
            snap = os.path.join(d, "snapshots", commit)
            files = {}
            for fn in sorted(os.listdir(snap)) if os.path.isdir(snap) else []:
                if not (fn.endswith(".mxq") or fn.endswith(".safetensors")):
                    continue
                fp = os.path.join(snap, fn)
                real = os.path.realpath(fp)
                sha, how = _sha_cached(real)
                files[fn] = {"blob": os.path.basename(real), "size": os.path.getsize(real),
                             "sha256": sha, "sha256_source": how,
                             "blob_name_equals_sha256": os.path.basename(real) == sha}
            rec["files"] = files
            out[f"{name}/{side}"] = rec
    return out


def env_record(run_id, method, rule, run_args):
    from importlib import metadata
    vers = {}
    for p in PKGS:
        try:
            vers[p] = metadata.version(p)
        except Exception:
            vers[p] = None
    lscpu = sh(["lscpu"])
    model = next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name")), lscpu[:200])
    mem = next((l for l in open("/proc/meminfo") if l.startswith("MemTotal")), "").strip()
    return {
        "run_id": run_id, "method": method,
        "cpu_model": model,
        "gpu": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "memory": mem,
        "npu_device": {"/dev/aries0": os.path.exists("/dev/aries0"),
                       "ls": sh(["ls", "-l", "/dev/aries0"])},
        "kernel": platform.release(), "os": sh(["uname", "-a"]),
        "python": sys.version.split()[0], "executor_python": os.path.join(PROJECT, ".venv", "bin", "python3"),
        "packages": vers,
        "git_branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_commit": sh(["git", "rev-parse", "HEAD"]),
        "git_tracked_dirty": tracked_dirty() or "",
        "fsrr_switches": {k: v for k, v in os.environ.items() if k.startswith("FSRR_")},
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "llm_snapshots": llm_snapshots(),
        "run_scenario_args": run_args,
        "planned_end_rule": rule or ("03_offline/offline_report.md 1-6: planned end = anchor event "
                                     "(last combo apply_done + min(timer_s, run_s) | commit + hold_s | "
                                     "revert_start + hold_s | exhausted); valid if last metrics row "
                                     ">= planned end - 2 s"),
        "wrapper_sha256": {os.path.relpath(p, PROJECT): sha256(p) for p in
                           sorted(glob.glob(os.path.join(HERE, "*.py")))
                           + sorted(glob.glob(os.path.join(PROJECT, "jsa_rerun", "06_results", "*.py")))},
    }


def main():
    if "--" not in sys.argv:
        raise SystemExit("usage: run_scenario_jsa.py ... -- <run_scenario args>")
    k = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--hf-hub-offline", default="1",
                    help="HF_HUB_OFFLINE for this run's processes only (v3.4 A; '' = leave unset)")
    a = ap.parse_args(sys.argv[1:k])
    rs_args = sys.argv[k + 1:]
    dirty = tracked_dirty()
    if dirty:
        print(f"[jsa] REFUSING to run: tracked files have uncommitted changes:\n{dirty}", flush=True)
        return 3
    spec = importlib.util.spec_from_file_location("run_scenario", os.path.join(PROJECT, "scripts", "run_scenario.py"))
    rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
    root = os.path.abspath(a.out_root)
    os.makedirs(root, exist_ok=True)
    rs.RUNS = root                                  # in-memory redirect only
    if a.hf_hub_offline != "":
        # v3.4 A: this process and its children only (executor, LLM child); the HF
        # cache's W8 snapshot is then used without a Hub lookup.
        os.environ["HF_HUB_OFFLINE"] = a.hf_hub_offline
    before = set(os.listdir(root))
    sys.argv = ["run_scenario.py"] + rs_args
    rc = rs.main()
    new = sorted(set(os.listdir(root)) - before)
    if len(new) != 1:
        print(f"[jsa] could not identify the run directory: {new}", flush=True)
        return 4
    rd = os.path.join(root, new[0])
    json.dump(env_record(a.run_id, a.method, a.rule, rs_args), open(os.path.join(rd, "run_env.json"), "w"),
              indent=1)
    print(f"[jsa] run_dir={rd} run_id={a.run_id}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
