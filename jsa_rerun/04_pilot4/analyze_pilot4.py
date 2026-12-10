#!/usr/bin/env python3
"""v4.3 S-stage pass rules. Written before the S2 smoke runs and before any pilot 4 run;
not changed after results are seen (changes, if any, go to changes_after_start.md).

Code under test: jsa_impl 457136d (F10 on top of 60e0adf).

S2. Switch-off CPU smoke test, 3 runs (s2_1..s2_3), same command as pilots 1-3:
  boundguard.py --schedule scratchpad/smoke/smoke_cpu.yaml --duration 30 --adaptive-mode 1
  --auto_start_all --combo-duration combination_stable=6 combination_burst=6 cand_1=8 cand_2=10
  --combo-trigger cand_1=validate cand_2=validate, env FSRR_RATE_REPLICATE=1
  FSRR_FRAME_BUFFER=12 FSRR_NO_AUTOADVANCE=1, every FSRR_PHASE_TS/ACCT_CUM/SHED/REVERT_BG_SYNC
  unset. Reference: the 12b77b4 log of pilot 1 (scratchpad/smoke/log_off_base.txt, copied to
  04_pilot4/smoke/log_off_base_12b77b4.txt). The pilot 3 log (60e0adf) is shown beside, not judged.
  A run passes when all four hold:
   1 log without [Headless] lines, every number together with a preceding '-' or '+' masked
     (sed -E 's/[-+]?[0-9]+(\\.[0-9]+)?/N/g'): line count and line order equal the reference
     masked the same way (diff empty).
   2 per-candidate decisions equal the reference: for cand_1, cand_2 the decision class read
     from the [Executor] lines (skip | advance:saturated | advance:not-draining | advance:v-above |
     commit:v | commit:slope), and the end path (committed X | revert to X | exhausted) from
     "commit-and-stay: committed" / "revert" / "Wrote results with best deployment".
   3 metrics.csv header equals the reference header.
   4 zero lines containing "[T]", "ACCT", "feeder_cfg" or "bg_gen".
  Reported, not judged: raw backlog_slope per candidate (reference, pilot 3 run, 3 new runs) and
  the decision threshold (qos_slope_threshold = 0.5; commit:slope needs slope < -0.5, checked
  only when not saturated and V > eps). A sign difference passes when 2 holds.
  Any of the three runs failing -> S-stage fails.

S3 (read-only). Reported as found:
  1 pilot 3 T1-T5 run_manifest.json repo_commit == 60e0adf, and the dirty flag if recorded;
    missing record -> "확인 못 함".
  2 wrapper end: how run_scenario_jsa.py ends a run (waits for exit / ends at a fixed time); if a
    fixed time, the margin after the revert planned end; < 30 s -> raise only the wrapper margin.
  3 oracle_summary.py: run verdict on pilot 2 R13 and pilot 4 P5 equals a hand computation from
    the last-10 s rows printed in the report (independent code path, 4.2 rules); placement
    summary and oracle rule on hand-made inputs covering 5/5, 1-4/5, 0/5, 판정 불가 mixed, a <1%
    throughput tie decided by condition-B rank, and no satisfying placement (-> oracle 없음 with
    reason). Equal on every case -> pass (used by item 7 below).

S5. Pilot 4 runs (04_pilot4/pilot4_plan.json; valid attempt = last attempt in pilot4_state.jsonl),
  all with FSRR_PHASE_TS=1 FSRR_ACCT_CUM=1 FSRR_REVERT_BG_SYNC=1 HF_HUB_OFFLINE=1:
   P1 Q3 BoundGuard, 04_pilot3 diagnostic schedule (= T1)
   P2 Q3 BoundGuard, campaign schedule (= T5)
   P3 Q5 BoundGuard, campaign schedule
   P4 Q1.3 GPU Stop-restart, campaign schedule
   P5 Q3 exhaustive run, all-CPU placement cccc (= plan run B2-q3-exh-cccc, Adaptive path)
  Pass items:
   1 P1: path == revert; revert_llm_move_needed == 예; inside [revert_start, revert_done] a parent
     bg_sync_start and bg_sync_ready, a child bg_sync_ready outcome=loaded; a bg_first_token after
     revert_start whose device is the revert target's LLM device; placement_check at=revert and
     at=end both result=match.
   2 P2: decision order equals 7/29 q3 BoundGuard: cand_1 skip, cand_2 reject, cand_3 reject,
     cand_4 reject, cand_5 commit (same reading as analyze_pilot3.py item 4).
   3 P1-P5: judge.py verdict 유효 (planned end reached, required events, acct_final, run-end gap in
     [0, 3] = pilot 1 analyze_pilot.py value, transition xfer_lost sum == acct_final, no load
     FAILED, n_exec_start as planned, and the 4.7 bg_gen rules).
   4 P1, P2, P3, P5: per LLM child (pid): bg_gen lines exist for every call while it ran; seq runs
     1..n with no gap and no repeat; the first bg_gen (seq 1) start_mono and end_mono each within
     0.01 s of the same child's bg_first_token gen_start_mono and its [T] mono; where bg_gen_end
     exists, n_calls == number of bg_gen lines. A child without bg_gen_end is listed with its
     reason (from the log: stop order / run end / kill), not failed. A child that printed
     bg_first_token but has no seq 1 fails. "Every call" is read as: no seq gap and, for a child
     with bg_gen_end, the count match.
   5 P3: three NPU bg_gen lines (seq 2, middle, last of the NPU child) checked by hand: call length
     = end_mono - start_mono equals total_ms/1000 within 0.002 s; if t_decode_s is present,
     (n_out - 1)/t_decode_s equals decode_tps within 1 % relative. t_decode_s absent -> that part
     "확인 못 함" and dropped from the pass condition (the length check stays).
   6 P4: n_exec_start == 3; losses from the restarts attach to transitions (restart pseudo
     transitions carry xfer_lost) and the per-view sum check passes (judge, as in 3).
   7 P5: oracle_summary.run_verdict on P5 equals the hand computation (S3-3).
   8 S2: all three runs pass.
  Re-run rules (v4.3 S5): unintended restart (실행 실패) -> one rerun, failed directory kept;
  instrumentation bug -> one fix + rerun, written down; a new commit -> P1-P5 and S2 all again;
  a second failure -> stop.

Must report (not judged): bg_gen per device for P1, P2, P3, P5: call count, median call length,
completed token/s over the run's LLM-up span and over [first rate_change, run end], decode_tps
(empty -> "확인 못 함").
"""
import csv, json, os, re, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "jsa_rerun", "06_results"))

SMOKE = os.path.join(HERE, "smoke")
SLOPE_TH = 0.5
MASK = re.compile(r"[-+]?[0-9]+(\.[0-9]+)?")


def _masked(path):
    return [MASK.sub("N", l.rstrip("\n")) for l in open(path, errors="replace")
            if not l.startswith("[Headless]")]


def _decisions(path):
    dec, slopes, end = {}, {}, None
    for l in open(path, errors="replace"):
        m = re.search(r"QoS-validate combo=(\S+) .*backlog_slope=(\S+)/s", l)
        if m:
            slopes[m.group(1)] = m.group(2)
        m = re.search(r"QoS-triggered advance: (\S+?):.*in combo=(\S+)", l)
        if m:
            dec[m.group(2)] = "advance:" + {"saturated": "saturated"}.get(m.group(1), m.group(1))
        m = re.search(r"QoS-trigger: combo=(\S+) validated \(V", l)
        if m:
            dec[m.group(1)] = "commit:v"
        m = re.search(r"QoS-trigger: combo=(\S+) .*backlog draining", l)
        if m:
            dec[m.group(1)] = "commit:slope"
        m = re.search(r"backlog not draining .*combo=(\S+)", l)
        if m:
            dec[m.group(1).rstrip(".;,")] = "advance:not-draining"
        if "skip" in l.lower() and "[Executor]" in l and "nothing to skip" not in l:
            m = re.search(r"(cand_\d+)", l)
            if m:
                dec.setdefault(m.group(1), "skip")
        m = re.search(r"commit-and-stay: committed '(\S+)'", l)
        if m:
            end = f"committed {m.group(1)}"
        if re.search(r"\brevert", l, re.I) and "[Executor]" in l and end is None:
            m = re.search(r"(cand_\d+|combination_\w+)", l)
            end = f"revert to {m.group(1) if m else '?'}"
        m = re.search(r"Wrote results with best deployment: (\S+)", l)
        if m:
            dec["_best"] = m.group(1)
    dec["_end"] = end
    return dec, slopes


def s2():
    base = os.path.join(SMOKE, "log_off_base_12b77b4.txt")
    bm, (bd, bs) = _masked(base), _decisions(base)
    bh = open(os.path.join(SMOKE, "m_off_base_12b77b4.csv")).readline()
    p3d, p3s = _decisions(os.path.join(SMOKE, "log_off_pilot3_60e0adf.txt"))
    out = {"reference_decisions": bd, "slopes": {"12b77b4": bs, "pilot3_60e0adf": p3s},
           "slope_threshold": SLOPE_TH, "runs": {}}
    for i in (1, 2, 3):
        lp = os.path.join(SMOKE, f"log_off_s2_{i}.txt")
        nm = _masked(lp)
        d, s = _decisions(lp)
        diff = subprocess.run(["diff", "-", lp + ".masked"], input="", capture_output=True, text=True)
        open(lp + ".masked", "w").write("\n".join(nm) + "\n")
        open(base + ".masked", "w").write("\n".join(bm) + "\n")
        diff = subprocess.run(["diff", base + ".masked", lp + ".masked"], capture_output=True, text=True).stdout
        hdr = open(os.path.join(SMOKE, f"m_off_s2_{i}.csv")).readline()
        bad = sum(1 for l in open(lp, errors="replace")
                  if any(t in l for t in ("[T]", "ACCT", "feeder_cfg", "bg_gen")))
        c = {"1": nm == bm, "2": d == bd, "3": hdr == bh, "4": bad == 0}
        out["slopes"][f"s2_{i}"] = s
        out["runs"][f"s2_{i}"] = {"pass": all(c.values()), "criteria": c, "lines": [len(bm), len(nm)],
                                  "masked_diff": diff, "decisions": d, "n_forbidden_lines": bad}
    out["pass"] = all(r["pass"] for r in out["runs"].values())
    return out


if __name__ == "__main__" and sys.argv[1:] == ["s2"]:
    r = s2()
    json.dump(r, open(os.path.join(HERE, "s2_result.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(r, indent=1, ensure_ascii=False))


# ---------------- S5 ----------------
import export_phase_times as ept  # noqa: E402
import export_load as EL  # noqa: E402
import judge  # noqa: E402
import oracle_summary as OSM  # noqa: E402

JULY_ORDER = [("cand_1", "skip"), ("cand_2", "reject"), ("cand_3", "reject"), ("cand_4", "reject"),
              ("cand_5", "commit")]


def runs():
    plan = {r["run_id"]: r for r in json.load(open(os.path.join(HERE, "pilot4_plan.json")))["runs"]}
    st = [json.loads(l) for l in open(os.path.join(HERE, "pilot4_state.jsonl"))]
    last = {}
    for s in st:
        last[s["run_id"]] = s
    return {rid.split("-")[1]: (os.path.join(PROJECT, s["run_dir"]), plan[rid], s)
            for rid, s in last.items() if s.get("run_dir")}, st


def order(a, ev):
    out = []
    for c in a.get("candidates") or []:
        if c["skip"]:
            out.append((c["combo"], "skip"))
        elif a.get("committed") == c["combo"] and a.get("path") == "commit":
            out.append((c["combo"], "commit"))
        else:
            out.append((c["combo"], "reject"))
    if any(e["ev"] == "revert_start" for e in ev):
        out.append(("revert", a.get("reverted_to")))
    return out


def children(ev):
    kids = {}
    for e in ev:
        if e.get("side") == "child" and e.get("pid"):
            kids.setdefault(e["pid"], []).append(e)
    return kids


def item4(ev, run_end_mono):
    res, ok = {}, True
    for pid, es in children(ev).items():
        gens = [e for e in es if e["ev"] == "bg_gen"]
        ft = next((e for e in es if e["ev"] == "bg_first_token"), None)
        end = [e for e in es if e["ev"] == "bg_gen_end"]
        loaded = any(e["ev"] == "bg_sync_ready" and e.get("outcome") == "loaded" for e in es)
        if not loaded and not gens:
            continue
        seqs = [int(e["seq"]) for e in gens]
        r = {"device": next((e.get("device") for e in es if e.get("device")), ""), "n_bg_gen": len(gens),
             "seq_ok": seqs == list(range(1, len(seqs) + 1)), "has_end": bool(end)}
        if ft is not None:
            g1 = next((e for e in gens if e["seq"] == "1"), None)
            if g1 is None:
                r["first_match"] = False
            else:
                ds = abs(float(g1["start_mono"]) - float(ft["gen_start_mono"]))
                de = abs(float(g1["end_mono"]) - ft["mono"])
                r["first_dstart_s"], r["first_dend_s"] = round(ds, 4), round(de, 4)
                r["first_match"] = ds <= 0.01 and de <= 0.01
        else:
            r["first_match"] = None if not gens else False
        if end:
            r["n_calls_match"] = int(end[0]["n_calls"]) == len(gens)
        else:
            stop = [e for e in ev if e["ev"] == "apply_start" and e.get("scope") == "bg" and e.get("action") == "stop"
                    and e.get("pid") == pid]
            r["no_end_reason"] = ("stopped by bg.sync / shutdown, child printed no bg_gen_end (killed or exited "
                                  "before the line)" if stop else "child alive at run end / no stop record")
        good = r["seq_ok"] and (r["first_match"] in (True, None)) and r.get("n_calls_match", True)
        r["pass"] = good
        ok = ok and good
        res[pid] = r
    return ok, res


def llm_stats(ev, t_from=None):
    by = {}
    for e in ev:
        if e["ev"] != "bg_gen":
            continue
        by.setdefault(e.get("device"), []).append(e)
    out = {}
    for dev, gs in by.items():
        lens = [float(g["end_mono"]) - float(g["start_mono"]) for g in gs]
        span0 = min(float(g["start_mono"]) for g in gs)
        span1 = max(float(g["end_mono"]) for g in gs)
        n_out = sum(int(g["n_out"]) for g in gs)
        dt = [g.get("decode_tps", "") for g in gs]
        d = {"n_calls": len(gs), "median_call_s": round(statistics.median(lens), 3), "n_out_sum": n_out,
             "tok_per_s_over_device_span": round(n_out / (span1 - span0), 2) if span1 > span0 else None,
             "decode_tps": "확인 못 함 (engine이 decode 시간을 주지 않음)" if all(x == "" for x in dt) else dt}
        if t_from is not None:
            gg = [g for g in gs if float(g["end_mono"]) > t_from]
            d["n_out_after_rate_change"] = sum(int(g["n_out"]) for g in gg)
        out[dev] = d
    return out


def s5():
    R, st = runs()
    out = {"attempts": st, "items": {}, "report": {}}
    an, evs = {}, {}
    for k, (d, pl, s) in sorted(R.items()):
        an[k] = ept.analyze(d)
        evs[k] = ept.parse_T(os.path.join(d, "executor.log"))
    if "P1" in an:
        a, ev = an["P1"], evs["P1"]
        rs = next((e["mono"] for e in ev if e["ev"] == "revert_start"), None)
        rd = next((e["mono"] for e in ev if e["ev"] == "revert_done"), None)
        w = [e for e in ev if rs is not None and rd is not None and rs <= e["mono"] <= rd]
        import yaml
        cfg = yaml.safe_load(open(os.path.join(R["P1"][0], "schedule_snapshot.yaml")))
        tgt = a.get("reverted_to")
        tdev = next((e.get("execution") for e in (cfg.get(tgt) or {}).values()
                     if isinstance(e, dict) and e.get("display") == "none"), None)
        par = [any(e["ev"] == n and e.get("side") == "parent" for e in w) for n in ("bg_sync_start", "bg_sync_ready")]
        ch = [e.get("outcome") for e in w if e["ev"] == "bg_sync_ready" and e.get("side") == "child"]
        ft = next((e for e in ev if e["ev"] == "bg_first_token" and rs is not None and e["mono"] >= rs
                   and e.get("device") == tdev), None)
        pcr, pce = a.get("placement_check_revert") or {}, a.get("placement_check_end") or {}
        p = (a.get("path") == "revert" and a.get("revert_llm_move_needed") == "예" and all(par) and "loaded" in ch
             and ft is not None and pcr.get("result") == "match" and pce.get("result") == "match")
        out["items"]["1"] = {"pass": p, "path": a.get("path"), "move_needed": a.get("revert_llm_move_needed"),
                             "bg_sync_parent": par, "child_ready": ch, "target_llm_device": tdev,
                             "first_token_device": ft and ft.get("device"), "placement_revert": pcr,
                             "placement_end": pce}
        out["report"]["P1_revert"] = {k: a.get(k) for k in ("reverted_to", "revert_bg_sync_s", "revert_vision_swap_s",
                                                            "E3_s", "L_s", "revert_bg_first_token")}
    if "P2" in an:
        o = order(an["P2"], evs["P2"])
        out["items"]["2"] = {"pass": o == JULY_ORDER, "p2_order": o, "july_order": JULY_ORDER}
    j = {}
    for k, (d, pl, s) in sorted(R.items()):
        v = judge.judge(d, pl["method"])
        j[k] = {x: v.get(x) for x in ("verdict", "path", "missing", "v34_reasons", "llm_reasons", "llm_flags",
                                       "n_exec_start", "n_exec_start_planned", "last_minus_planned_s")}
    out["items"]["3"] = {"pass": len(j) == 5 and all(x["verdict"] == "유효" for x in j.values()), "runs": j}
    i4, ok4 = {}, True
    for k in ("P1", "P2", "P3", "P5"):
        if k in evs:
            ok, r = item4(evs[k], None)
            i4[k] = r
            ok4 = ok4 and ok and bool(r)
    out["items"]["4"] = {"pass": ok4 and len(i4) == 4, "children": i4}
    if "P3" in evs:
        npu = [e for e in evs["P3"] if e["ev"] == "bg_gen" and e.get("device") == "npu"]
        by = {}
        for e in npu:
            by.setdefault(e["pid"], []).append(e)
        rows, okl, has_dec = [], True, False
        if by:
            pid, gs = max(by.items(), key=lambda kv: len(kv[1]))
            pick = [gs[1] if len(gs) > 1 else gs[0], gs[len(gs) // 2], gs[-1]]
            for g in pick:
                L = float(g["end_mono"]) - float(g["start_mono"])
                r = {"pid": pid, "seq": g["seq"], "start_mono": g["start_mono"], "end_mono": g["end_mono"],
                     "len_s": round(L, 4), "total_ms": g["total_ms"], "n_out": g["n_out"],
                     "decode_tps": g.get("decode_tps"), "t_decode_s": g.get("t_decode_s")}
                r["len_ok"] = abs(L - float(g["total_ms"]) / 1000.0) <= 0.002
                okl = okl and r["len_ok"]
                if g.get("t_decode_s"):
                    has_dec = True
                    calc = (int(g["n_out"]) - 1) / float(g["t_decode_s"])
                    r["decode_ok"] = abs(calc - float(g["decode_tps"])) / float(g["decode_tps"]) <= 0.01
                    okl = okl and r["decode_ok"]
                rows.append(r)
        out["items"]["5"] = {"pass": bool(rows) and okl, "rows": rows,
                             "decode_part": "checked" if has_dec else "확인 못 함 (t_decode_s 없음; 통과 조건에서 뺌)"}
    if "P4" in an:
        jj = j.get("P4", {})
        tr = [t for t in an["P4"].get("transitions") or [] if t.get("kind") == "restart" or "restart" in str(t.get("kind"))]
        out["items"]["6"] = {"pass": jj.get("n_exec_start") == 3 and jj.get("verdict") == "유효",
                             "n_exec_start": jj.get("n_exec_start"),
                             "restart_transitions": [{x: t.get(x) for x in ("phase", "who", "kind", "xfer_lost")}
                                                     for t in tr],
                             "acct_final_xfer_lost": {v: x["xfer_lost"] for v, x in
                                                      ((an["P4"].get("acct_final") or {}).get("views") or {}).items()}}
    if "P5" in R:
        sys.argv = sys.argv[:1]
        import importlib.util
        sp = importlib.util.spec_from_file_location("s3c", os.path.join(HERE, "s3_oracle_check.py"))
        s3c = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3c)
        h, o = s3c.hand(R["P5"][0]), OSM.run_verdict(R["P5"][0])
        out["items"]["7"] = {"pass": h["verdict"] == o["verdict"], "hand": h, "oracle_summary": o}
    s2r = json.load(open(os.path.join(HERE, "s2_result.json")))
    out["items"]["8"] = {"pass": s2r["pass"], "runs": {k: v["pass"] for k, v in s2r["runs"].items()}}
    for k in ("P1", "P2", "P3", "P5"):
        if k in evs:
            rc = next((e["mono"] for e in evs[k] if e["ev"] == "rate_change" and e.get("combo") == "combination_burst"),
                      None)
            out["report"][f"{k}_llm"] = llm_stats(evs[k], rc)
    loads = []
    for k, (d, pl, s) in sorted(R.items()):
        rows, _ = EL.analyze(d, k)
        loads += rows
    with open(os.path.join(HERE, "load_pilot4.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EL.FIELDS)
        w.writeheader(); w.writerows(loads)
    out["report"]["load_post"] = {f"{r['run']}:{r['view']}": r["ratio"] for r in loads if r["segment"] == "post_load"}
    out["report"]["per_run"] = {k: {x: an[k].get(x) for x in ("path", "committed", "reverted_to", "L_s", "E1_s",
                                                              "E2_s", "E3_s", "k_evaluated", "xfer_lost",
                                                              "miss_rate_acct_final", "revert_placement",
                                                              "revert_llm_move_needed", "llm_final_device")}
                                for k in an}
    out["pass"] = all(v["pass"] for v in out["items"].values())
    return out


if __name__ == "__main__" and sys.argv[1:] == ["s5"]:
    r = s5()
    json.dump(r, open(os.path.join(HERE, "pilot4_analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    for k, v in r["items"].items():
        print(k, v["pass"])
    print("ALL", r["pass"])
