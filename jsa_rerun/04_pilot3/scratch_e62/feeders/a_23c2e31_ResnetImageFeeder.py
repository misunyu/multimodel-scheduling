class ResnetImageFeeder:
    """Class for feeding image samples to ResNet model input queues honoring per-view infps."""

    def __init__(self, image_dir, view_frame_queues, resnet_views, shutdown_flag, model_settings=None, default_interval_sec=0.5):
        """
        Args:
            image_dir: Directory of sample images to cycle through
            view_frame_queues: Dict view_name -> frame_queue
            resnet_views: Set of view_names that are running ResNet
            shutdown_flag: Event/flag to stop feeding
            model_settings: Dict view_name -> {model, execution, infps}
            default_interval_sec: Fallback interval if infps not provided
        """
        self.image_dir = image_dir
        self.view_frame_queues = view_frame_queues
        self._queue_lock = threading.Lock()  # Protects view_frame_queues for adaptive deploy swaps
        self.resnet_views = set(resnet_views or [])
        self.shutdown_flag = shutdown_flag
        self.model_settings = model_settings or {}
        self.default_interval_sec = max(0.0, float(default_interval_sec) if default_interval_sec else 0.5)
        # Track dropped frames per view due to full queue (for CNN/ResNet)
        try:
            self.drop_counts = {v: 0 for v in (view_frame_queues or {}).keys()}
            self.enqueue_counts = {v: 0 for v in (view_frame_queues or {}).keys()}
        except Exception:
            self.drop_counts = {}
            self.enqueue_counts = {}
        # JSA I3: views under latest-value shedding (only ever filled when FSRR_SHED=1)
        self.shed_views = set()
        # Compute per-view interval from infps
        self.view_intervals = {}
        for v in self.resnet_views:
            try:
                infps = self.model_settings.get(v, {}).get("infps", None)
                if infps is None:
                    interval = self.default_interval_sec
                else:
                    inf = float(infps)
                    interval = (1.0 / inf) if inf > 0 else None
                self.view_intervals[v] = interval
            except Exception:
                self.view_intervals[v] = self.default_interval_sec
        self._images = []
        self._index_map = {}
        try:
            import os
            self._images = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
                            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        except Exception as e:
            print(f"[ResnetImageFeeder] Failed to list images in {image_dir}: {e}")
            self._images = []
        if not self._images:
            print("[ResnetImageFeeder] No images found. Feeder will be idle.")

    def update_intervals(self, model_settings):
        """Recalculate per-view enqueue intervals from updated model_settings at runtime."""
        self.model_settings = model_settings or self.model_settings
        for v in self.resnet_views:
            try:
                infps = self.model_settings.get(v, {}).get("infps", None)
                if infps is None:
                    interval = self.default_interval_sec
                else:
                    inf = float(infps)
                    interval = (1.0 / inf) if inf > 0 else None
                self.view_intervals[v] = interval
            except Exception:
                self.view_intervals[v] = self.default_interval_sec

    def swap_view_queue(self, view_name, new_queue):
        """Thread-safe swap of the frame queue for a view (used by adaptive deploy)."""
        with self._queue_lock:
            self.view_frame_queues[view_name] = new_queue
            if view_name not in self.drop_counts:
                self.drop_counts[view_name] = 0
            print(f"[ResnetImageFeeder] Swapped queue for {view_name}")

    def start_feed_thread(self):
        thread = threading.Thread(target=self.feed_queues, daemon=True)
        thread.start()
        return thread

    def reset_counters(self):
        """Reset drop counters (used at measurement window start)."""
        try:
            for v in list(self.drop_counts.keys()):
                self.drop_counts[v] = 0
        except Exception:
            pass

    def _next_image(self, view_name):
        if not self._images:
            return None
        idx = self._index_map.get(view_name, 0)
        if idx >= len(self._images):
            idx = 0
        path = self._images[idx]
        self._index_map[view_name] = idx + 1
        try:
            import cv2
            img = cv2.imread(path)
            return img
        except Exception as e:
            print(f"[ResnetImageFeeder] Failed to read image {path}: {e}")
            return None

    def feed_queues(self):
        global_exit_flag = False
        # Track last enqueue time per view
        last_ts = {v: 0.0 for v in self.resnet_views}
        min_sleep = 0.005
        while not self.shutdown_flag.is_set() and not global_exit_flag:
            now = time.time()
            try:
                for view_name in list(self.resnet_views):
                    with self._queue_lock:
                        q = self.view_frame_queues.get(view_name)
                    if q is None:
                        continue
                    interval = self.view_intervals.get(view_name, self.default_interval_sec)
                    if interval is None:
                        # If interval is None (infps <= 0), skip feeding this view
                        continue
                    _lt = last_ts.get(view_name, 0.0)
                    if _RATE_REPLICATE:
                        if _lt <= 0.0:
                            n_copies = 1
                            last_ts[view_name] = now
                        else:
                            n_copies = int((now - _lt) / interval)
                            last_ts[view_name] = _lt + n_copies * interval
                    else:
                        n_copies = 1 if ((now - _lt) >= interval) else 0
                        if n_copies:
                            last_ts[view_name] = now
                    for _ in range(n_copies):
                        img = self._next_image(view_name)
                        if img is None:
                            break
                        if _SHED and view_name in self.shed_views:
                            _shed_drain(view_name, q)
                        if _ACCT_ON:
                            ACCT.add(view_name, "arrived")
                        try:
                            q.put_nowait((img, now))
                            try:
                                self.enqueue_counts[view_name] = int(self.enqueue_counts.get(view_name, 0)) + 1
                            except Exception:
                                pass
                        except queue.Full:
                            if _ACCT_ON:
                                ACCT.add(view_name, "qfull")
                            try:
                                self.drop_counts[view_name] = int(self.drop_counts.get(view_name, 0)) + 1
                            except Exception:
                                pass
                        except (EOFError, BrokenPipeError, OSError):
                            pass
            except Exception as e:
                print(f"[ResnetImageFeeder ERROR] {e}")
            time.sleep(min_sleep)