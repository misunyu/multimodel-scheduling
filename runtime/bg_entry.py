"""Standalone entry for one isolated background generative model.

Launched as its own process (``python -m runtime.bg_entry ...``) by
``BackgroundManager`` so that torch/transformers live ONLY here -- the vision
onnxruntime-gpu workers never share a process with torch's cuDNN. This module
imports nothing from the Qt / vision stack; it only needs the LLM engine.

Protocol:
  - loads the model on the given device,
  - writes ``--ready`` file once loaded (parent waits on it),
  - generates in a loop until SIGTERM/SIGINT, then disposes and exits.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys


def _tlog(event, **kv):
    # JSA I1: child-side [T] line (FSRR_PHASE_TS=1 only; same format as the parent)
    if os.environ.get("FSRR_PHASE_TS", "0") != "1":
        return
    import time as _tt
    kvs = " ".join(f"{k}={str(v).replace(' ', '')}" for k, v in kv.items())
    print(f"[T] {_tt.time():.3f} {_tt.monotonic():.3f} {event} {kvs}".rstrip(), flush=True)


def main() -> int:
    _tlog("bg_sync_start", side="child", pid=os.getpid())
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", required=True)  # gpu | cpu | npu
    ap.add_argument("--ready", required=True)    # path to touch when loaded
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    tag = f"[bg-llm {args.model}/{args.device}]"
    stop = {"flag": False}

    def _on_signal(signum, _frame):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    import time as _tm
    _t_load0 = _tm.time()
    try:
        from runtime.llm_engine import LLMEngine
        engine = LLMEngine(args.model, args.device, max_new_tokens=args.max_new_tokens)
    except Exception as e:
        print(f"{tag} load FAILED: {type(e).__name__}: {e}", flush=True)
        # v3.4 F3: the ready file below is still written ("failed"); record the outcome.
        _tlog("bg_sync_ready", side="child", model=args.model, device=args.device,
              outcome="load_failed", load_ms=f"{(_tm.time() - _t_load0) * 1000:.0f}",
              error=type(e).__name__, pid=os.getpid())
        # Still signal ready so the parent does not block for the full timeout.
        try:
            open(args.ready, "w").write("failed")
        except Exception:
            pass
        return 1

    print(f"{tag} loaded ({engine.load_ms:.0f} ms); generating continuously", flush=True)
    try:
        open(args.ready, "w").write("ready")
    except Exception:
        pass
    _tlog("bg_sync_ready", side="child", model=args.model, device=args.device,
          outcome="loaded", load_ms=f"{engine.load_ms:.0f}", pid=os.getpid())

    # A VLM (qwen2_vl) needs an image input; the mobilint NPU build errors on a
    # None image. The background job only exists to generate continuously and
    # create device contention, so a fixed dummy frame is sufficient (its output
    # is never consumed). LLMs ignore this.
    dummy_frame = None
    if getattr(engine, "kind", "llm") == "vlm":
        try:
            import numpy as _np
            dummy_frame = _np.zeros((448, 448, 3), dtype=_np.uint8)
        except Exception:
            dummy_frame = None
        # qwen2_vl's conv3d patch-embed hits a cuDNN sublibrary version mismatch
        # on this box. Disabling cuDNN in THIS process only (bg_entry is torch-
        # isolated; the vision onnxruntime workers run in separate processes and
        # are unaffected) falls back to the native conv path (~840 ms/64-token,
        # fine for a contention-only background job).
        if args.device == "gpu":
            try:
                import torch as _torch
                _torch.backends.cudnn.enabled = False
                print(f"{tag} cuDNN disabled for VLM (native conv fallback)", flush=True)
            except Exception:
                pass

    _first = True
    _n_calls, _n_out_sum = 0, 0
    while not stop["flag"]:
        try:
            _r = engine.infer(frame=dummy_frame, max_new_tokens=args.max_new_tokens)
            _end_mono, _end_ep = _tm.monotonic(), _tm.time()
            if _first:
                # v3.4 F3: no per-token record exists; the first generate() call that
                # returns tokens on this device is recorded. gen_start = return time
                # minus its total_ms; the first token lies inside that call.
                _first = False
                try:
                    _tot = float(_r.get("total_ms", 0.0))
                    _tlog("bg_first_token", side="child", model=args.model, device=args.device,
                          basis="first_generate_return", n_out=_r.get("n_out", ""),
                          total_ms=f"{_tot:.0f}",
                          gen_start_mono=f"{_tm.monotonic() - _tot / 1000.0:.3f}",
                          pid=os.getpid())
                except Exception:
                    pass
            # v4.3 F10: one line per generate() call. start = return time minus the
            # engine's total_ms (the timed generate() span). infer() is called without
            # measure_prefill, so the engine gives no decode time: decode_tps and
            # t_decode_s stay empty.
            _n_calls += 1
            try:
                _tot = float(_r.get("total_ms", 0.0)) / 1000.0
                _n_out = int(_r.get("n_out", 0) or 0)
                _n_out_sum += _n_out
                _tlog("bg_gen", side="child", model=args.model, device=args.device, seq=_n_calls,
                      start_mono=f"{_end_mono - _tot:.3f}", end_mono=f"{_end_mono:.3f}",
                      start_epoch=f"{_end_ep - _tot:.3f}", end_epoch=f"{_end_ep:.3f}",
                      n_out=_n_out, total_ms=f"{_tot * 1000.0:.0f}", decode_tps="", t_decode_s="",
                      pid=os.getpid())
            except Exception:
                pass
        except Exception as e:
            print(f"{tag} infer error: {type(e).__name__}: {e}", flush=True)
            break
    _tlog("bg_gen_end", side="child", model=args.model, device=args.device, n_calls=_n_calls,
          n_out_sum=_n_out_sum, pid=os.getpid())
    try:
        engine.dispose()
    except Exception:
        pass
    print(f"{tag} stopped", flush=True)
    _tlog("apply_done", scope="bg", side="child", action="stop", model=args.model,
          device=args.device, pid=os.getpid())
    return 0


if __name__ == "__main__":
    sys.exit(main())
