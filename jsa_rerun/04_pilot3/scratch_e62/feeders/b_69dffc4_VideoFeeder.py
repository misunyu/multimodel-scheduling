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
        self.yolo_views = set(yolo_views or [])
        self.shutdown_flag = shutdown_flag
        self.model_settings = model_settings or {}
        # Track dropped frames per view due to full queue (these are deadline misses:
        # a request that cannot be admitted never completes in time).
        self.drop_counts = {v: 0 for v in view_frame_queues.keys()}
        # Total requests offered per view (admitted + dropped) — denominator for miss rate.
        self.offered_counts = {v: 0 for v in view_frame_queues.keys()}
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
                self.offered_counts[v] = 0
        except Exception:
            pass
        # We intentionally do not reset last_enqueue_ts to preserve pacing; only metrics reset is needed.
        
    def feed_queues(self):
        """Generate requests at each view's infps, decoupled from source frame rate.

        Pacing is driven by the wall clock, not by frame arrival, so target rates
        above the source FPS are met by duplicating the most recent frame. Every
        due enqueue counts as an offered request; a full queue counts as a drop
        (an inadmissible request = a deadline miss).
        """
        global_exit_flag = False
        last_frame = None
        # Small tick to support high rates (e.g., 4ms tick -> up to ~250 req/s pacing).
        min_sleep = 0.002

        while not self.shutdown_flag.is_set() and not global_exit_flag:
            try:
                # Refresh the latest frame without blocking (drain any backlog).
                try:
                    while True:
                        last_frame = self.video_queue.get_nowait()
                except queue.Empty:
                    pass
                if last_frame is None:
                    try:
                        last_frame = self.video_queue.get(timeout=1)
                    except queue.Empty:
                        continue

                now = time.time()
                for view_name in list(self.yolo_views):
                    if view_name not in self.view_frame_queues:
                        continue
                    interval = self.view_intervals.get(view_name)  # None -> every tick
                    last_ts = self.last_enqueue_ts.get(view_name, 0.0)
                    if (interval is None) or ((now - last_ts) >= interval):
                        self.last_enqueue_ts[view_name] = now
                        try:
                            self.offered_counts[view_name] += 1
                        except Exception:
                            pass
                        frame_q = self.view_frame_queues[view_name]
                        try:
                            frame_q.put_nowait((last_frame.copy(), now))
                        except queue.Full:
                            try:
                                self.drop_counts[view_name] += 1
                            except Exception:
                                pass
                        except (EOFError, BrokenPipeError, OSError):
                            pass
                time.sleep(min_sleep)
            except Exception as e:
                print(f"[feed_queues ERROR] {e}")
                if self.shutdown_flag.is_set() or global_exit_flag:
                    break
