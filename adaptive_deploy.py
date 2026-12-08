"""
Adaptive deployment manager for hot-swapping model workers when devices change.

This module is ONLY invoked when the use_adaptive_deploy checkbox is checked.
It keeps models on the same device running and gracefully transitions models
whose device changes by starting the new worker in the background and
switching over once it is ready.
"""
import copy
import os
import queue
import yaml
from threading import Event, Thread
from queue import Queue

from view_handlers import ACCT as _ACCT, _ACCT_ON, mark_first_done as _mark_first_done

# JSA I1: phase timestamps (same format as unified_viewer._tlog). Default OFF.
_PHASE_TS = os.environ.get("FSRR_PHASE_TS", "0") == "1"


def _tlog(event, **kv):
    if not _PHASE_TS:
        return
    import time as _tt
    kvs = " ".join(f"{k}={str(v).replace(' ', '')}" for k, v in kv.items())
    print(f"[T] {_tt.time():.3f} {_tt.monotonic():.3f} {event} {kvs}".rstrip(), flush=True)


def _qlen(q):
    try:
        return int(q.qsize()) if q is not None else 0
    except Exception:
        return 0


from model_processors import (
    run_yolo_cpu_process,
    run_resnet_cpu_process,
    run_yolo_gpu_process,
    run_resnet_gpu_process,
    worker_target,
    classify_view,
)


def _frame_buffer():
    """Per-view input-queue depth (the fluid model's buffer B), same source of
    truth as UnifiedViewer: FSRR_FRAME_BUFFER, default 2 = prior behavior.

    Hot-swapped views used to get a hard-coded maxsize=2 regardless of the
    configured depth, so any view that was ever hot-swapped silently ran with a
    150x shallower queue than the views that were not. That is a measurement
    bias, not a policy: a shallower queue converts backlog into drops and cuts
    wait time, which lowers ell_i (and hence V(t)) for reasons unrelated to the
    placement being evaluated. Output queues stay at 1 (they gate display)."""
    try:
        fb = int(os.environ.get("FSRR_FRAME_BUFFER", "2"))
        return fb if fb >= 1 else 1
    except Exception:
        return 2


def _output_queue_attr(view_name):
    """Return the attribute name used on UnifiedViewer for the output queue of a view."""
    if view_name in ("view1", "view2"):
        return f"{view_name}_output_queue"
    return f"{view_name}_result_queue"


def _same_device(old_cfg, new_cfg):
    """Return True when model AND execution device are identical."""
    if not old_cfg or not new_cfg:
        return False
    return (old_cfg.get("model", "") == new_cfg.get("model", "")
            and old_cfg.get("execution", "cpu") == new_cfg.get("execution", "cpu"))


def _create_worker_thread(view_name, cfg, frame_queue, output_queue, shutdown_event, ready_event):
    """Create (but do not start) the appropriate worker thread for *cfg*.

    Registry-driven routing (replaces the old "yolov4" substring test); device from
    the schedule's execution token (cpu/gpu/npu). Returns None for a generative
    (llm/vlm — deferred) or unknown model, so the caller can skip the hot-swap.
    """
    model = cfg.get("model", "")
    execution = cfg.get("execution", "cpu")

    target, kind, device = worker_target(model, execution)
    if target is None:
        print(f"[AdaptiveDeploy] No vision worker for {view_name}: model={model} "
              f"execution={execution} (generative/deferred or unknown).")
        return None
    return Thread(
        target=target,
        args=(frame_queue, output_queue, shutdown_event),
        kwargs={"view_name": view_name, "model_name": model, "ready_event": ready_event},
        daemon=True,
    )


class AdaptiveDeployManager:
    """Manages adaptive (hot-swap) deployment transitions on a UnifiedViewer.

    Usage (from unified_viewer.py):
        mgr = AdaptiveDeployManager(viewer)
        mgr.execute(schedule_file, combination_name)
    """

    # Named views whose queues/processes live as attributes on the viewer
    NAMED_VIEWS = ("view1", "view2", "view3", "view4")

    def __init__(self, viewer):
        self.viewer = viewer

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_combination(schedule_file, combination_name):
        """Parse a schedule YAML and return model_settings dict for one combination.

        Returns (settings_dict, views_without_model_set, headless_ids_list).
        This does NOT touch the viewer — it is a pure read operation.
        """
        with open(schedule_file, "r") as f:
            config = yaml.safe_load(f) or {}

        combo_key = combination_name
        if combo_key not in config and config:
            combo_key = next(iter(config))

        settings = {}
        views_without = set()
        headless_ids = []

        if combo_key in config:
            for model_config_name, model_config in (config[combo_key] or {}).items():
                if not isinstance(model_config, dict) or "display" not in model_config:
                    continue
                view_name = model_config.get("display")
                vnorm = str(view_name).strip().lower() if view_name is not None else ""

                if (not vnorm) or (vnorm in {"none", "off", "hidden", "no", "false", "0"}):
                    safe_name = str(model_config_name).replace(" ", "_")
                    hid = f"headless_{safe_name}"
                    headless_ids.append(hid)
                    settings[hid] = {
                        "model": model_config.get("model", ""),
                        "execution": model_config.get("execution", "cpu"),
                        "infps": model_config.get("infps", None),
                        "slo_ms": model_config.get("slo_ms", None),
                    }
                    continue

                if vnorm in {"view1", "view2", "view3", "view4"}:
                    settings[vnorm] = {
                        "model": model_config.get("model", ""),
                        "execution": model_config.get("execution", "cpu"),
                        "infps": model_config.get("infps", None),
                        # Carry L_SLO through the hot-swap path too, otherwise a
                        # swapped view reverts to the 1000/infps fallback deadline.
                        "slo_ms": model_config.get("slo_ms", None),
                    }

        for vn in ("view1", "view2", "view3", "view4"):
            if vn not in settings:
                views_without.add(vn)
                settings[vn] = {"model": "", "execution": "cpu"}

        return settings, views_without, headless_ids, combo_key

    def execute(self, schedule_file, combination_name):
        """Perform an adaptive combination switch.

        Key difference from the non-adaptive path: we do NOT call
        viewer.initialize_model_settings() which would replace model_settings
        and views_without_model atomically, causing a brief state where
        metrics reads 0. Instead we parse the YAML independently and
        update the viewer's state incrementally, keeping kept-view
        handler references and stats intact throughout.
        """
        v = self.viewer

        # --- 1. Snapshot old state -------------------------------------------
        old_settings = copy.deepcopy(v.model_settings)
        old_yolo_views = set(getattr(v, 'yolo_views', set()))
        old_resnet_views = set(getattr(v, 'resnet_views', set()))

        # --- 2. Parse new settings WITHOUT touching the viewer ---------------
        new_settings, new_views_without, new_headless_ids, combo_key = \
            self._parse_combination(schedule_file, combination_name)

        # --- 3. Per-view comparison & hot-swap -------------------------------
        kept_views = set()
        swapped_views = set()

        for vname in self.NAMED_VIEWS:
            old_cfg = old_settings.get(vname, {})
            new_cfg = new_settings.get(vname, {})

            # View unused in both old and new
            old_unused = not old_cfg.get("model", "")
            new_unused = not new_cfg.get("model", "")
            if old_unused and new_unused:
                kept_views.add(vname)
                continue

            # View newly unused -> stop old worker
            if new_unused and not old_unused:
                self._stop_view_worker(vname)
                swapped_views.add(vname)
                continue

            # View newly used -> start fresh worker
            if old_unused and not new_unused:
                self._start_fresh_view(vname, new_cfg)
                swapped_views.add(vname)
                continue

            if _same_device(old_cfg, new_cfg):
                print(f"[AdaptiveDeploy] {vname}: same device ({new_cfg.get('execution','cpu')}), keeping worker")
                kept_views.add(vname)
            else:
                print(f"[AdaptiveDeploy] {vname}: device changed "
                      f"({old_cfg.get('execution','cpu')} -> {new_cfg.get('execution','cpu')}), hot-swapping")
                self._hot_swap_view(vname, old_cfg, new_cfg)
                swapped_views.add(vname)

        # --- 4. Incrementally update viewer state (kept views stay intact) ---
        # Update model_settings in-place: overwrite entries for swapped views,
        # keep existing entries for kept views so handler references stay valid.
        # For kept views, propagate the new infps so live feeders pick up the
        # rate change (the placement is the same but the input rate may have
        # changed between the two combos).
        for vname in self.NAMED_VIEWS:
            if vname in swapped_views:
                v.model_settings[vname] = new_settings[vname]
            elif vname in kept_views:
                old_cfg = v.model_settings.get(vname, {}) or {}
                new_infps = (new_settings.get(vname, {}) or {}).get("infps", None)
                if new_infps is not None and old_cfg.get("infps") != new_infps:
                    old_cfg["infps"] = new_infps
                    v.model_settings[vname] = old_cfg
        # Update views_without_model
        v.views_without_model = new_views_without
        # Update combination name and schedule label
        v.current_combination = combo_key
        v.schedule_file = schedule_file
        v.requested_combination = combination_name
        try:
            v.info_window.update_schedule_name(f"Current Schedule: {combo_key}")
        except Exception:
            pass
        # Update headless ids for new combination
        v.headless_ids = new_headless_ids
        # Update model_settings for headless entries
        for hid in new_headless_ids:
            if hid in new_settings:
                v.model_settings[hid] = new_settings[hid]

        # --- 5. Handle headless views (stop all old, start new) -----
        self._restart_headless(old_settings, new_settings)

        # --- 6. Update feeder yolo/resnet view-sets --------------------------
        self._update_feeders(old_yolo_views, old_resnet_views, swapped_views, new_settings)

        # --- 7. Push updated input intervals to running feeders --------------
        # Even when every view kept its worker (same placement, only infps
        # changed) we must still re-arm the per-model send intervals so the
        # rate change actually takes effect. Without this, the feeders keep
        # using the previous combo's intervals indefinitely.
        try:
            if getattr(v, 'video_feeder', None):
                v.video_feeder.update_intervals(v.model_settings)
            if getattr(v, 'resnet_feeder', None):
                v.resnet_feeder.update_intervals(v.model_settings)
        except Exception as e:
            print(f"[AdaptiveDeploy] failed to push updated intervals: {e}")
        if _PHASE_TS:
            _tlog("rate_change", combo=combo_key, path="hot_swap",
                  rates=",".join(f"{vn}:{(v.model_settings.get(vn) or {}).get('infps')}"
                                 for vn in self.NAMED_VIEWS if vn not in new_views_without))

        print(f"[AdaptiveDeploy] Transition complete. kept={kept_views}, swapped={swapped_views}")

    # ------------------------------------------------------------------
    # Internal: hot-swap a single named view
    # ------------------------------------------------------------------
    def _hot_swap_view(self, vname, old_cfg, new_cfg):
        """Start new worker in background; once ready, switch queues and stop old worker."""
        v = self.viewer
        import time as _t
        _swap_t0 = _t.time()  # transition start (for delta measurement, work 2)
        _tlog("apply_start", scope="view", view=vname, combo=getattr(v, 'requested_combination', ''),
              model=new_cfg.get("model", ""), frm=old_cfg.get("execution", "cpu"),
              to=new_cfg.get("execution", "cpu"),
              backlog=_qlen(getattr(v, f"{vname}_frame_queue", None)))

        # References to old resources
        old_shutdown = getattr(v, f"{vname}_shutdown_event", None)
        old_process = getattr(v, f"{vname}_process", None)
        old_frame_q = getattr(v, f"{vname}_frame_queue", None)
        old_output_q = getattr(v, _output_queue_attr(vname), None)

        # Create new resources
        new_frame_q = Queue(maxsize=_frame_buffer())
        new_output_q = Queue(maxsize=1)
        new_shutdown = Event()
        ready_event = Event()

        new_process = _create_worker_thread(vname, new_cfg, new_frame_q, new_output_q, new_shutdown, ready_event)
        if new_process is None:
            # Generative/deferred or unknown model: nothing to hot-swap to. Stop the
            # old worker so the view goes idle rather than serving a stale placement.
            self._stop_view_worker(vname)
            return
        new_process.start()

        # Watcher thread: waits for ready, then atomically swaps queues
        def _watcher():
            if _ACCT_ON:
                _ACCT.xfer_begin()
            try:
                _watcher_body()
            finally:
                if _ACCT_ON:
                    _ACCT.xfer_end()

        def _watcher_body():
            ready_event.wait()  # blocks until model loaded
            print(f"[AdaptiveDeploy] {vname}: new worker ready, switching queues")

            # 1. Hand the inherited input backlog to the new worker BEFORE the
            #    feeder is repointed: new_frame_q is still empty at this point,
            #    so FIFO order is preserved and everything fits (same depth).
            moved, lost = self._transfer(old_frame_q, new_frame_q)

            # 2. Swap feeder input queue (thread-safe via lock)
            self._swap_feeder_queue(vname, new_cfg, new_frame_q)
            if _ACCT_ON:
                # v3.4 F1: keep the replaced input queue until the run ends
                _ACCT.retire(vname, old_frame_q, "in", "hot_swap",
                             getattr(v, 'requested_combination', ''))

            # 3. Swap handler output queue (atomic under GIL)
            handler = getattr(v, f"{vname}_handler", None)
            if handler is not None:
                _mark_first_done(new_output_q, combo=getattr(v, 'requested_combination', ''),
                                 model=new_cfg.get("model", ""), device=new_cfg.get("execution", "cpu"),
                                 path="hot_swap")
                handler.result_queue = new_output_q
                if _ACCT_ON:
                    _ACCT.retire(vname, old_output_q, "out", "hot_swap",
                                 getattr(v, 'requested_combination', ''))

            # 4. Stop old worker
            if old_shutdown is not None:
                old_shutdown.set()
            if old_process is not None and old_process.is_alive():
                old_process.join(timeout=3.0)

            # 5. Sweep stragglers the feeder pushed to the old queue during the
            #    swap, then drain the OUTPUT queue only -- matching mode 0, which
            #    drains output queues but deliberately preserves input backlog.
            m2, l2 = self._transfer(old_frame_q, new_frame_q)
            moved += m2
            lost += l2
            _out_lost = _qlen(old_output_q) if _ACCT_ON else 0
            self._drain(old_output_q)
            if _ACCT_ON and (lost or _out_lost):
                # JSA I2: frames lost while handing the view to the new worker
                _ACCT.add(vname, "xfer_lost", lost + _out_lost)
            print(f"[AdaptiveDeploy] {vname}: backlog preserved across hot-swap "
                  f"(moved={moved} dropped={lost})")

            # 5. Install new resources on the viewer
            setattr(v, f"{vname}_frame_queue", new_frame_q)
            setattr(v, _output_queue_attr(vname), new_output_q)
            setattr(v, f"{vname}_shutdown_event", new_shutdown)
            setattr(v, f"{vname}_process", new_process)

            import time as _t2
            _delta = _t2.time() - _swap_t0
            # delta = transition start (worker launch) -> queues switched + old
            # worker stopped (service on this view resumes on the new worker).
            print(f"[AdaptiveDeploy] {vname}: hot-swap complete "
                  f"(delta={_delta*1000:.0f}ms)")
            _tlog("apply_done", scope="view", view=vname,
                  combo=getattr(v, 'requested_combination', ''),
                  delta_ms=f"{_delta*1000:.0f}", moved=moved, lost=lost,
                  out_lost=(_out_lost if _ACCT_ON else ""))

        watcher = Thread(target=_watcher, name=f"adaptive_watcher_{vname}", daemon=True)
        if _ACCT_ON:
            _ACCT.xfer_launch()
        watcher.start()

    # ------------------------------------------------------------------
    # Internal: stop a view worker (view becomes unused)
    # ------------------------------------------------------------------
    def _stop_view_worker(self, vname):
        v = self.viewer
        _tlog("apply_start", scope="view", view=vname, combo=getattr(v, 'requested_combination', ''),
              kind="stop", backlog=_qlen(getattr(v, f"{vname}_frame_queue", None)))
        ev = getattr(v, f"{vname}_shutdown_event", None)
        proc = getattr(v, f"{vname}_process", None)
        if ev is not None:
            ev.set()
        if proc is not None and proc.is_alive():
            proc.join(timeout=3.0)
        _n = ""
        if _ACCT_ON:
            _n = (_qlen(getattr(v, f"{vname}_frame_queue", None))
                  + _qlen(getattr(v, _output_queue_attr(vname), None)))
            if _n:
                _ACCT.add(vname, "xfer_lost", _n)
        # Drain queues
        self._drain(getattr(v, f"{vname}_frame_queue", None))
        self._drain(getattr(v, _output_queue_attr(vname), None))
        print(f"[AdaptiveDeploy] {vname}: stopped (no longer used)")
        _tlog("apply_done", scope="view", view=vname, kind="stop", lost=_n)

    # ------------------------------------------------------------------
    # Internal: start a fresh view worker (view newly used)
    # ------------------------------------------------------------------
    def _start_fresh_view(self, vname, cfg):
        v = self.viewer
        _tlog("apply_start", scope="view", view=vname, combo=getattr(v, 'requested_combination', ''),
              kind="fresh", model=cfg.get("model", ""), to=cfg.get("execution", "cpu"),
              backlog=_qlen(getattr(v, f"{vname}_frame_queue", None)))
        # Reuse the view's existing input queue when there is one, exactly as
        # UnifiedViewer.initialize_processes does (create-once, then reuse), so
        # any backlog the view already carries survives the transition. Only
        # allocate when the view has never been set up.
        frame_q = getattr(v, f"{vname}_frame_queue", None)
        if frame_q is None:
            frame_q = Queue(maxsize=_frame_buffer())
        output_q = Queue(maxsize=1)
        shutdown_ev = Event()
        if _ACCT_ON:
            _ACCT.retire(vname, getattr(v, _output_queue_attr(vname), None), "out", "fresh",
                         getattr(v, 'requested_combination', ''))
        _mark_first_done(output_q, combo=getattr(v, 'requested_combination', ''),
                         model=cfg.get("model", ""), device=cfg.get("execution", "cpu"), path="fresh")

        setattr(v, f"{vname}_frame_queue", frame_q)
        setattr(v, _output_queue_attr(vname), output_q)
        setattr(v, f"{vname}_shutdown_event", shutdown_ev)

        proc = _create_worker_thread(vname, cfg, frame_q, output_q, shutdown_ev, ready_event=None)
        if proc is None:
            return
        proc.start()
        setattr(v, f"{vname}_process", proc)

        # Update yolo/resnet set
        model = cfg.get("model", "")
        if classify_view(model) == "yolo":
            v.yolo_views.add(vname)
            v.resnet_views.discard(vname)
        else:
            v.resnet_views.add(vname)
            v.yolo_views.discard(vname)

        print(f"[AdaptiveDeploy] {vname}: started fresh ({cfg.get('execution','cpu')})")
        # worker launched; there is no ready signal on this path (ready_event=None)
        _tlog("apply_done", scope="view", view=vname, kind="fresh")

    # ------------------------------------------------------------------
    # Internal: restart all headless workers
    # ------------------------------------------------------------------
    def _restart_headless(self, old_settings, new_settings):
        v = self.viewer
        # Stop old headless
        for ev in (getattr(v, 'headless_shutdown_events', {}) or {}).values():
            try:
                ev.set()
            except Exception:
                pass
        for proc in (getattr(v, 'headless_processes', []) or []):
            if proc and proc.is_alive():
                proc.join(timeout=3.0)
        for q in (getattr(v, 'headless_frame_queues', {}) or {}).values():
            self._drain(q)
        for q in (getattr(v, 'headless_output_queues', {}) or {}).values():
            self._drain(q)

        # Reset headless containers
        v.headless_frame_queues = {}
        v.headless_output_queues = {}
        v.headless_shutdown_events = {}
        v.headless_processes = []

        # Start new headless workers (reuse viewer's existing logic for headless in initialize_processes)
        # We only call the headless portion; named views are already handled above.
        for hid in list(getattr(v, 'headless_ids', []) or []):
            if hid not in v.headless_frame_queues:
                v.headless_frame_queues[hid] = Queue(maxsize=_frame_buffer())
            if hid not in v.headless_output_queues:
                v.headless_output_queues[hid] = Queue(maxsize=1)
            if hid not in v.headless_shutdown_events:
                v.headless_shutdown_events[hid] = Event()

            cfg = v.model_settings.get(hid, {})
            proc = _create_worker_thread(
                hid, cfg,
                v.headless_frame_queues[hid],
                v.headless_output_queues[hid],
                v.headless_shutdown_events[hid],
                ready_event=None,
            )
            if proc is None:
                continue
            proc.start()
            v.headless_processes.append(proc)

            model = cfg.get("model", "")
            if classify_view(model) == "yolo":
                v.yolo_views.add(hid)
            else:
                v.resnet_views.add(hid)

    # ------------------------------------------------------------------
    # Internal: update feeders after swap
    # ------------------------------------------------------------------
    def _update_feeders(self, old_yolo, old_resnet, swapped_views, new_settings):
        """Synchronise feeder view-sets and queue maps for swapped views."""
        v = self.viewer

        for vname in swapped_views:
            cfg = new_settings.get(vname, {})
            model = cfg.get("model", "")

            # Update yolo/resnet membership
            if classify_view(model) == "yolo":
                v.yolo_views.add(vname)
                v.resnet_views.discard(vname)
            elif model:
                v.resnet_views.add(vname)
                v.yolo_views.discard(vname)
            else:
                v.yolo_views.discard(vname)
                v.resnet_views.discard(vname)

        # Push updated view_frame_queues into feeders
        if getattr(v, 'video_feeder', None):
            v.video_feeder.yolo_views = set(v.yolo_views)
            v.video_feeder.update_intervals(v.model_settings)
        if getattr(v, 'resnet_feeder', None):
            v.resnet_feeder.resnet_views = set(v.resnet_views)
            v.resnet_feeder.update_intervals(v.model_settings)

    # ------------------------------------------------------------------
    # Internal: swap feeder queue for a view
    # ------------------------------------------------------------------
    def _swap_feeder_queue(self, vname, cfg, new_frame_q):
        v = self.viewer
        model = cfg.get("model", "")
        if classify_view(model) == "yolo":
            feeder = getattr(v, 'video_feeder', None)
        else:
            feeder = getattr(v, 'resnet_feeder', None)
        if feeder is not None:
            feeder.swap_view_queue(vname, new_frame_q)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    @staticmethod
    def _drain(q):
        if q is None:
            return
        try:
            while True:
                q.get_nowait()
        except Exception:
            pass

    @staticmethod
    def _transfer(src, dst):
        """Move pending input frames from *src* to *dst*, oldest first.

        A hot-swap hands a view over to a new worker; the frames already queued
        for that view are still valid work and the new worker can serve them.
        Dropping them would (a) contradict the measurement principle stated in
        UnifiedViewer._drain_and_close_all_queues -- input frame queues persist
        across phase transitions so the next phase sees the backlog it inherited
        -- and (b) hand mode 1/2 a free queue flush that mode 0/3/4 never gets,
        which biases every adaptive-vs-non-adaptive comparison. It would also
        make Q(k) identically zero at every transition, which is exactly the
        quantity the fluid model T_stable = Q(k)/(mu* - lambda) is about.

        Returns the number of frames moved. Frames that do not fit are dropped
        (reported separately) -- dst has the same depth as src, so this only
        happens if dst already refilled.
        """
        if src is None or dst is None:
            return 0, 0
        moved = lost = 0
        while True:
            try:
                item = src.get_nowait()
            except Exception:
                break
            try:
                dst.put_nowait(item)
                moved += 1
            except Exception:
                lost += 1
        return moved, lost
