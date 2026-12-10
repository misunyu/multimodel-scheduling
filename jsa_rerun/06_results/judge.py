#!/usr/bin/env python3
"""JSA 4.7 completion verdict for one run directory: 유효 / 계측 실패 / 실행 실패.

The exit code does not decide. The rule uses the path table of
03_offline/offline_report.md 1-6:
  * planned observation end = anchor event + armed timer (export_phase_times.analyze);
  * metrics.csv must reach it: last row epoch >= planned end - 2 s (1 s tick, row
    written before stop_execution; tolerance fixed in 1-6 from the 7/29 residuals);
  * the path's mandatory events must all be present;
  * run_manifest.json and run_env.json must exist.
A run that reached its planned end but lacks a mandatory record -> 계측 실패.
A run whose process ended before its planned end -> 실행 실패.
v4.3 4.7 (added before pilot 4): bg_gen completeness per LLM child (llm_rules) -> 계측 실패.
"""
import json, os, sys, yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_phase_times as ept

TOL_S = 2.0
# v3.4 6절: run-end accounting tolerance = pilot 1 analyze_pilot.py item 5 value
# (gap in [0, 3]: worker 1 + output queue 1 + handler 1).
GAP_MIN, GAP_MAX = 0, 3


def _sig(cfg, combo):
    c = cfg.get(combo) or {}
    return tuple(sorted((e.get("model"), e.get("execution")) for e in c.values() if isinstance(e, dict)))


def required_missing(run_dir, method, ev, res, rows):
    """List of missing mandatory records for this method and the path it took."""
    miss = []
    has = lambda name, **f: any(e["ev"] == name and all(e.get(k) == v for k, v in f.items()) for e in ev)
    cnt = lambda name, **f: sum(1 for e in ev if e["ev"] == name and all(e.get(k) == v for k, v in f.items()))
    if not has("warmup_reset"):
        miss.append("warmup_reset")
    if not has("rate_change", combo="combination_burst"):
        miss.append("rate_change combo=combination_burst")
    if any(float(r["v_score"]) > 1.0 for r in rows) and not has("first_violation"):
        miss.append("first_violation")
    cands = ept.candidates(ev)
    for c in cands:
        if "apply_done_combo" not in c:
            miss.append(f"apply_done combo={c['combo']}")
    # every per-view / bg apply_start has its apply_done
    for scope in ("view", "bg"):
        a = cnt("apply_start", scope=scope)
        d = sum(1 for e in ev if e["ev"] == "apply_done" and e.get("scope") == scope
                and e.get("side", "parent") == "parent")
        if a != d:
            miss.append(f"apply_start/apply_done scope={scope} {a}/{d}")
    path = res.get("path")
    cs = [c for c in cands if c["combo"].startswith("cand_")]
    if method in ("BoundGuard", "C", "A"):
        if not has("controller_active"):
            miss.append("controller_active")
    if method in ("BoundGuard", "C"):
        for c in cs:
            if "skip" in c:
                continue
            for k in ("validate_start", "validate_end"):
                if k not in c:
                    miss.append(f"{k} {c['combo']}")
        if method == "C" and any("skip" in c for c in cs):
            miss.append("skip present under FSRR_NO_AUTOADVANCE")
    if method == "A":
        for c in cs:
            if not ("advance" in c or "cand_timeout" in c):
                if not (c is cs[-1] and path in ("revert", "exhausted_hold_current")):
                    miss.append(f"advance|cand_timeout {c['combo']}")
    if path == "revert" and not (has("revert_start") and has("revert_done")):
        miss.append("revert_start/revert_done")
    if path == "exhausted_no_decision" and not has("exhausted"):
        miss.append("exhausted")
    if method == "Stop-restart":
        cfg = yaml.safe_load(open(os.path.join(run_dir, "schedule_snapshot.yaml")))
        combos = [c["combo"] for c in cands]
        moves = sum(1 for a, b in zip(combos, combos[1:]) if _sig(cfg, a) != _sig(cfg, b))
        if cnt("restart_start") < moves or cnt("restart_done") < moves:
            miss.append(f"restart_start/done {cnt('restart_start')}/{cnt('restart_done')} < {moves}")
    # background: each parent bg change is bracketed, each child start reports ready
    if cnt("bg_sync_start", side="parent") != cnt("bg_sync_ready", side="parent"):
        miss.append("bg_sync_start/ready parent unpaired")
    starts = sum(1 for e in ev if e["ev"] == "apply_done" and e.get("scope") == "bg"
                 and e.get("action") == "start" and e.get("outcome") == "ready")
    if cnt("bg_sync_ready", side="child") < starts:
        miss.append(f"bg_sync_ready side=child {cnt('bg_sync_ready', side='child')} < {starts}")
    # v3.4 F3: records added in pilot 2 (only required when that switch is on)
    if any(e["ev"] == "validate_end" for e in ev):
        for e in ev:
            if e["ev"] == "validate_end" and "lslo" not in e:
                miss.append(f"validate_end controller fields {e.get('combo')}"); break
    if path == "revert" and not has("placement_check", at="revert"):
        miss.append("placement_check at=revert")
    if not has("placement_check", at="end"):
        miss.append("placement_check at=end")
    return miss


def expected_exec_starts(run_dir, method):
    """1-4: mode 1 and Static start once; Stop-restart starts once plus once per
    placement-changing transition among the combos it runs (Q1.3 -> 3, Q3/Q5 -> 1)."""
    if method != "Stop-restart":
        return 1
    man = json.load(open(os.path.join(run_dir, "run_manifest.json")))
    cfg = yaml.safe_load(open(os.path.join(run_dir, "schedule_snapshot.yaml")))
    combos = [c for c in cfg if isinstance(cfg[c], dict)]
    if man.get("stop_after") in combos:
        combos = combos[:combos.index(man["stop_after"]) + 1]
    return 1 + sum(1 for a, b in zip(combos, combos[1:]) if _sig(cfg, a) != _sig(cfg, b))


def v34_rules(run_dir, method, ev, res, lines, acct_on):
    """v3.4 6절 additions -> (verdict or None, reasons)."""
    reasons, verdict = [], None
    llm_starts = sum(1 for e in ev if e["ev"] == "apply_start" and e.get("scope") == "bg"
                     and e.get("action") == "start")
    loaded = sum(1 for e in ev if e["ev"] == "bg_sync_ready" and e.get("side") == "child"
                 and e.get("outcome") == "loaded")
    if any("load FAILED" in l for l in lines):
        reasons.append("load FAILED in log"); verdict = "실행 실패"
    if loaded < llm_starts:
        reasons.append(f"child outcome=loaded {loaded} < LLM starts {llm_starts}"); verdict = "실행 실패"
    exp = expected_exec_starts(run_dir, method)
    n = res.get("n_exec_start")
    if n != exp:
        reasons.append(f"n_exec_start {n} != planned {exp} (unintended restart)"); verdict = "실행 실패"
    if acct_on and verdict is None:
        af = res.get("acct_final")
        if not af:
            reasons.append("acct_final missing"); verdict = "계측 실패"
        else:
            bad = {v: x["gap"] for v, x in af["views"].items() if not (GAP_MIN <= x["gap"] <= GAP_MAX)}
            if bad:
                reasons.append(f"acct_final gap outside [{GAP_MIN},{GAP_MAX}]: {bad}"); verdict = "계측 실패"
            # v4.1 E2 / 4.7: the per-transition xfer_lost must add up to acct_final per view
            tsum = {}
            for t in res.get("transitions") or []:
                if t.get("scope") == "view" and t.get("xfer_lost") is not None:
                    tsum[t["who"]] = tsum.get(t["who"], 0) + t["xfer_lost"]
            diff = {v: (tsum.get(v, 0), x["xfer_lost"]) for v, x in af["views"].items()
                    if tsum.get(v, 0) != x["xfer_lost"]}
            if diff:
                reasons.append(f"transition xfer_lost sum != acct_final (sum, final): {diff}")
                verdict = "계측 실패"
    return verdict, reasons, exp


# v4.3 4.7: LLM call records (F10, commit 457136d). Runs from earlier commits have none.
PRE_F10 = ("60e0adf", "23c2e31", "bb46836", "bae4117", "12b77b4")


def llm_rules(run_dir, ev):
    """-> (verdict or None, reasons, per-child flags). Per child pid: a child with
    bg_first_token needs bg_gen seq 1; seq must run 1..n without a gap or repeat; a
    bg_gen_end must have n_calls == number of bg_gen lines. Flags (not failures): 호출 0회
    (loaded, no finished call), 종료 요약 없음 (no bg_gen_end), decode 시간 없음."""
    try:
        commit = json.load(open(os.path.join(run_dir, "run_env.json"))).get("git_commit", "")
    except Exception:
        commit = ""
    if commit.startswith(PRE_F10):
        return None, [], {"_": "F10 이전 commit"}
    kids = {}
    for e in ev:
        if e.get("side") == "child" and e.get("pid") and (
                e["ev"] in ("bg_gen", "bg_gen_end", "bg_first_token")
                or (e["ev"] == "bg_sync_ready" and e.get("outcome") == "loaded")):
            kids.setdefault(e["pid"], []).append(e)
    reasons, verdict, flags = [], None, {}
    for pid, es in kids.items():
        gens = [e for e in es if e["ev"] == "bg_gen"]
        seqs = [int(e["seq"]) for e in gens]
        ft = [e for e in es if e["ev"] == "bg_first_token"]
        end = [e for e in es if e["ev"] == "bg_gen_end"]
        f = []
        if not gens:
            f.append("호출 0회")
        if not end:
            f.append("종료 요약 없음")
        if gens and all(e.get("decode_tps", "") == "" for e in gens):
            f.append("decode 시간 없음")
        dev = next((e.get("device") for e in es if e.get("device")), "")
        flags[pid] = {"device": dev, "n_bg_gen": len(gens), "flags": f}
        if ft and 1 not in seqs:
            reasons.append(f"child {pid}: bg_first_token without bg_gen seq 1"); verdict = "계측 실패"
        if seqs and seqs != list(range(1, len(seqs) + 1)):
            reasons.append(f"child {pid}: bg_gen seq not 1..n"); verdict = "계측 실패"
        for x in end:
            if int(x.get("n_calls", -1)) != len(gens):
                reasons.append(f"child {pid}: bg_gen_end n_calls {x.get('n_calls')} != {len(gens)}")
                verdict = "계측 실패"
    return verdict, reasons, flags


def judge(run_dir, method):
    out = {"run_dir": os.path.basename(run_dir), "method": method}
    man = os.path.join(run_dir, "run_manifest.json")
    env = os.path.join(run_dir, "run_env.json")
    out["has_manifest"], out["has_env"] = os.path.isfile(man), os.path.isfile(env)
    rc = json.load(open(man)).get("executor_rc") if out["has_manifest"] else None
    out["executor_rc"] = rc
    log = os.path.join(run_dir, "executor.log")
    lines = open(log, errors="replace").read().splitlines() if os.path.isfile(log) else []
    ev = ept.parse_T(log) if lines else []
    rows = ept.load_metrics(run_dir)
    res = ept.analyze(run_dir) if lines else {}
    out["path"] = res.get("path")
    pe = res.get("planned_end_epoch")
    last = float(rows[-1]["epoch_s"]) if rows and "epoch_s" in rows[0] else None
    out["planned_end_epoch"], out["last_row_epoch"] = pe, last
    out["last_minus_planned_s"] = (last - pe) if (pe is not None and last is not None) else None
    reached = (pe is not None and last is not None and last >= pe - TOL_S)
    finished = any("All combinations executed" in l for l in lines)
    out["log_all_combinations_executed"] = finished
    miss = required_missing(run_dir, method, ev, res, rows) if (ev and rows) else ["no [T] events or no metrics rows"]
    if not out["has_manifest"]:
        miss.append("run_manifest.json")
    if not out["has_env"]:
        miss.append("run_env.json")
    out["missing"] = miss
    if reached and not miss:
        out["verdict"] = "유효"
    elif reached or (pe is None and finished):
        out["verdict"] = "계측 실패"
    else:
        out["verdict"] = "실행 실패"
    # v3.4 6절 (load failure, unintended restart, run-end accounting). 실행 실패 wins over
    # 계측 실패; the v3.1 verdict is kept alongside.
    acct_on = any(l.startswith("[ACCT2]") or l.startswith("[ACCT_FINAL]") for l in lines)
    v, reasons, exp = v34_rules(run_dir, method, ev, res, lines, acct_on) if lines else (None, [], None)
    out["verdict_v31"] = out["verdict"]
    out["v34_reasons"], out["n_exec_start"], out["n_exec_start_planned"] = reasons, res.get("n_exec_start"), exp
    if v == "실행 실패" or (v == "계측 실패" and out["verdict"] == "유효"):
        out["verdict"] = v
    lv, lr, lf = llm_rules(run_dir, ev) if ev else (None, [], {})
    out["llm_reasons"], out["llm_flags"] = lr, lf
    if lv == "계측 실패" and out["verdict"] == "유효":
        out["verdict"] = lv
    # abnormal exit: before or after the last mandatory record
    if rc not in (0, None):
        wrote = [i for i, l in enumerate(lines) if "Wrote results with best deployment" in l]
        term = [i for i, l in enumerate(lines) if "terminate called" in l or "Traceback" in l]
        out["abnormal_exit_after_last_record"] = bool(wrote and reached and (not term or term[-1] > wrote[-1]))
    return out


if __name__ == "__main__":
    print(json.dumps(judge(sys.argv[1], sys.argv[2]), indent=1, ensure_ascii=False, default=str))
