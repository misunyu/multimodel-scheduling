"""Fill offline_report.tmpl.md with tables built from the check_*.json files."""
import collections, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common
J = lambda n: json.load(open(os.path.join(HERE, f"{n}.json")))
T = {}
pl = lambda x: ", ".join(f"{m}@{dv}" for m, dv in x.items()) if x else "–"

d = J("check_1_2"); L = []
L.append("| 묶음 | run 수 | 날짜 | 7/29 schedule ranking | 실제로 적용한 cand_1 | gkf rate (view당) | gkf 1위 | 판정 | 적용 배치 = gkf 1위 |")
L.append("|---|---|---|---|---|---|---|---|---|")
for k, v in d.items():
    if not isinstance(v, dict): continue
    rate = ", ".join(f"{m} {r}" for m, r in (v.get("gkf_rate") or {}).items()) or "–"
    ap = "; ".join(pl(x) for x in v.get("applied_cand_1_placement", [])) or "적용 없음"
    eq = v.get("applied_equals_gkf_top1"); eq = "–" if eq is None else ("예" if all(eq) else "아니오")
    L.append(f"| {k} | {v['runs']} | {','.join(v['dates'])} | `{v['ranking_file'][0] if v['ranking_file'] else '-'}` | {ap} | {rate} | {pl(v.get('gkf_top1'))} | {v['verdict']} | {eq} |")
T["T12"] = "\n".join(L)

d = J("check_1_3"); L = ["| Platform | Method | β_B | n | served | late (15 ms) | drop 마지막 행 | drop reset 포함 | miss 마지막 행 | miss reset 포함 | 두 방식 같음 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for c in d["cells"]:
    L.append(f"| {c['plat'].upper()} | {c['method']} | {c['beta']} | {c['n']} | {c['served']:.1f} | {c['late']:.1f} | {c['drop_last']:.1f} | {c['drop_incl']:.1f} | {c['miss_last']:.4f} | {c['miss_incl']:.4f} | {'예' if c['same_two_ways'] else '아니오'} |")
T["T13c"] = "\n".join(L)
L = ["| Run | served | late | drop 마지막 행 | drop reset 포함 | arrived (마지막 행) | arrived (reset 포함) | miss 마지막 행 | miss reset 포함 | `aggregate.json` drop (stable / burst / cand_1) | drop_count가 떨어진 행 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for x in d["runs"]:
    if x["method"] == "Stop-restart" and x["beta"] == "0.5":
        a = x["aggregate_phase_drops"]; rs = "; ".join(f"{r['ts'][11:]} {r['before']}→{r['after']}" for r in x["resets"])
        L.append(f"| `{x['name']}` | {x['served']} | {x['late']} | {x['drop_last']} | {x['drop_incl']} | {x['arrived_last']} | {x['arrived_incl']} | {x['miss_last']:.4f} | {x['miss_incl']:.4f} | {a.get('combination_stable')} / {a.get('combination_burst')} / {a.get('cand_1')} | {rs} |")
T["T13r"] = "\n".join(L)

d = J("check_1_4")
cnt = collections.defaultdict(collections.Counter)
for n, v in d["starts_per_run"].items(): cnt[(v["tag"], v["method"])][v["n_start_execution"]] += 1
L = ["| Scenario | Method | 횟수: run 수 |", "|---|---|---|"]
for k, v in sorted(cnt.items()): L.append(f"| {k[0]} | {k[1]} | {', '.join(f'{a}회: {b}' for a, b in sorted(v.items()))} |")
T["T14a"] = "\n".join(L)
L = ["| Run | reset 횟수 | drop_count가 떨어진 행 (시각, drop 직전→이 행, V 직전→이 행→다음 행) | metrics 기준 strict t_r | persist (s) | reset 없이 계산한 t_r (첫 행 기준 s, phase 범위) | persist (s) |", "|---|---|---|---|---|---|---|"]
def rng(v):
    return "–".join(str(int(x)) for x in sorted({v[0], v[-1]})) if v else "중도절단"
for e in d["stop_restart"]:
    f = "; ".join(f"{x['ts'][11:]} {x['prev']['drop']}→{x['this']['drop']}, V {x['prev']['v']:.2f}→{x['this']['v']:.2f}→{(x['next']['v'] if x['next'] else float('nan')):.2f}" for x in e["drop_falls"]) or "없음"
    cr = e.get("csv_rel"); nr = e.get("noreset")
    ctr = (f"첫 행 +{int(cr['t_r'])} s" if cr and cr["t_r"] is not None else (e["csv_t_r"][11:] if e["csv_t_r"] else "중도절단"))
    L.append(f"| `{e['run']}` | {e['n_start_execution']} | {f} | {ctr} | {e['csv_persist_s']} | {rng(nr['t_r_rel_first_row']) if nr else '–'} | {rng(nr['persist_s']) if nr else '–'} |")
T["T14b"] = "\n".join(L)

L = []
for r in common.main_runs():
    m = common.manifest(r["dir"])
    if m["executor_rc"] == 0: continue
    lg = common.log_lines(r["dir"])
    idx = lambda s: max(i for i, l in enumerate(lg) if s in l) + 1
    L.append(f"| `{r['name']}` | {len(lg)} | {idx('Wrote results with best deployment')} | {idx('QApplication loop exited')} | {idx('terminate called')} |")
T["T15"] = "\n".join(L)

d = J("check_1_6_7")
L = ["| Scenario | Method | 끝난 경로 | run 수 | 확정 / revert 후보 | 잔차 (s) | wallclock_s | metrics 행 수 | 최대 행 간격 (s) |", "|---|---|---|---|---|---|---|---|---|"]
for t in d["table"]:
    cr = ", ".join(t["committed"] + [f"revert→{x}" for x in t["reverted_to"]]) or "–"
    L.append(f"| {t['tag']} | {t['method']} | {t['path']} | {t['n']} | {cr} | {t['residual_min']:+.0f} ~ {t['residual_max']:+.0f} | {t['wall_min']}–{t['wall_max']} | {t['rows_min']}–{t['rows_max']} | {t['max_gap']:.0f} |")
T["T16"] = "\n".join(L)
L = ["| Scenario/Method | 후보 | label이 보인 run 수 | 경과 최소 / 중앙 / 최대 (s) | 설정된 후보 시간 (s) |", "|---|---|---|---|---|"]
for k, v in d["cand_label_elapsed"].items():
    for c, s_ in v.items():
        L.append(f"| {k} | {c} | {s_['n']} | {s_['min']:.0f} / {s_['median']:.1f} / {s_['max']:.0f} | {45 if c == 'cand_5' else 20} |")
T["T17"] = "\n".join(L)

s = open(os.path.join(HERE, "offline_report.tmpl.md")).read()
for k, v in T.items():
    s = s.replace("{{" + k + "}}", v)
assert "{{" not in s
open(os.path.join(HERE, "offline_report.md"), "w").write(s)
print("written", len(s))
