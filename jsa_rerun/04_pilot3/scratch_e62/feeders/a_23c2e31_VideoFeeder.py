class VideoFeeder:
    """Class for feeding video frames to model queues, honoring per-view input FPS (infps)."""

    def __init__(self, video_queue, view_frame_queues, yolo_views, shutdown_flag, model_settings=None):
        """
        Initialize the video feeder.

        Args:
            video_queue: Queue containing video frames
            view_frame_queues: Dictionary mapping view names to frame queues
            yolo_views: Set of views running YOLO models
            shutdown_flag: Flag to signal shutdown
            model_settings: Dict view_name -> {model, execution, infps}
        """
        self.video_queue = video_queue
        self.view_frame_queues = view_frame_queues
        self._queue_lock = threading.Lock()  # Protects view_frame_queues for adaptive deploy swaps
        self.yolo_views = set(yolo_views or [])
        self.shutdown_flag = shutdown_flag
        self.model_settings = model_settings or {}
        # Track dropped frames per view due to full queue
        self.drop_counts = {v: 0 for v in view_frame_queues.keys()}
        # Track successfully enqueued frames per view (for the transition
        # frame-accounting audit: enqueued == completed + dropped + residual).
        # Pure counter, no behavior change.
        self.enqueue_counts = {v: 0 for v in view_frame_queues.keys()}
        # JSA I3: views under latest-value shedding (only ever filled when FSRR_SHED=1)
        self.shed_views = set()
        # Compute per-view enqueue intervals from infps
        self.view_intervals = {}
        for v in self.yolo_views:
            try:
                infps = self.model_settings.get(v, {}).get("infps", None)
                if infps is None:
                    interval = None
                else:
                    inf = float(infps)
                    interval = (1.0 / inf) if inf > 0 else None
                self.view_intervals[v] = interval
            except Exception:
                self.view_intervals[v] = None
        # Last enqueue timestamps per view
        self.last_enqueue_ts = {v: 0.0 for v in self.yolo_views}
        
    def update_intervals(self, model_settings):
        """Recalculate per-view enqueue intervals from updated model_settings at runtime."""
        self.model_settings = model_settings or self.model_settings
        for v in self.yolo_views:
            try:
                infps = self.model_settings.get(v, {}).get("infps", None)
                if infps is None:
                    interval = None
                else:
                    inf = float(infps)
                    interval = (1.0 / inf) if inf > 0 else None
                self.view_intervals[v] = interval
            except Exception:
                self.view_intervals[v] = None

    def swap_view_queue(self, view_name, new_queue):
        """Thread-safe swap of the frame queue for a view (used by adaptive deploy)."""
        with self._queue_lock:
            self.view_frame_queues[view_name] = new_queue
            if view_name not in self.drop_counts:
                self.drop_counts[view_name] = 0
            print(f"[VideoFeeder] Swapped queue for {view_name}")

    def start_feed_thread(self):
        """Start the thread for feeding video frames to model queues."""
        thread = threading.Thread(target=self.feed_queues, daemon=True)
        thread.start()
        return thread

    def reset_counters(self):
        """Reset drop counters and any per-view timestamps (for warmup handling)."""
        try:
            for v in list(self.drop_counts.keys()):
                self.drop_counts[v] = 0
        except Exception:
            pass
        # We intentionally do not reset last_enqueue_ts to preserve pacing; only metrics reset is needed.

    def feed_queues(self):
        """Feed video frames to model queues, enforcing per-view infps intervals when provided."""
        global_exit_flag = False  # This should be passed from the main application
        # Source video FPS only limits max rate; per-view infps throttles enqueueing
        source_fps = 30.0
        try:
            import cv2
            cap = cv2.VideoCapture("./stockholm_1280x720.mp4")
            fps_read = cap.get(cv2.CAP_PROP_FPS)
            if fps_read > 1.0:
                source_fps = fps_read
            cap.release()
        except Exception as e:
            print(f"[feed_queues] Failed to read FPS, using default 30.0: {e}")
        min_sleep = max(0.001, 1.0 / (source_fps * 2.0))  # small sleep to avoid busy loop

        while not self.shutdown_flag.is_set() and not global_exit_flag:
            try:
                frame = self.video_queue.get(timeout=1)
                now = time.time()
                # Feed frames to all views that are running YOLO models
                for view_name in list(self.yolo_views):
                    with self._queue_lock:
                        frame_q = self.view_frame_queues.get(view_name)
                    if frame_q is None:
                        continue
                    interval = self.view_intervals.get(view_name)  # None means no throttle (enqueue every frame)
                    last_ts = self.last_enqueue_ts.get(view_name, 0.0)
                    if interval is None:
                        n_copies = 1
                        self.last_enqueue_ts[view_name] = now
                    elif _RATE_REPLICATE:
                        # Enqueue as many copies as the elapsed time earns at rate
                        # 1/interval, so the achieved rate == target infps even when
                        # infps > source fps (replication). Advance last_ts by whole
                        # intervals so no rate is lost or gained over time.
                        if last_ts <= 0.0:
                            n_copies = 1
                            self.last_enqueue_ts[view_name] = now
                        else:
                            n_copies = int((now - last_ts) / interval)
                            self.last_enqueue_ts[view_name] = last_ts + n_copies * interval
                    else:
                        n_copies = 1 if ((now - last_ts) >= interval) else 0
                        if n_copies:
                            self.last_enqueue_ts[view_name] = now
                    for _ in range(n_copies):
                        if _SHED and view_name in self.shed_views:
                            _shed_drain(view_name, frame_q)
                        if _ACCT_ON:
                            ACCT.add(view_name, "arrived")
                        try:
                            frame_q.put_nowait((frame.copy(), now))
                            try:
                                self.enqueue_counts[view_name] += 1
                            except Exception:
                                pass
                        except queue.Full:
                            if _ACCT_ON:
                                ACCT.add(view_name, "qfull")
                            try:
                                self.drop_counts[view_name] += 1
                            except Exception:
                                pass
                        except (EOFError, BrokenPipeError, OSError):
                            pass
                time.sleep(min_sleep)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[feed_queues ERROR] {e}")
                if self.shutdown_flag.is_set() or global_exit_flag:
                    break
