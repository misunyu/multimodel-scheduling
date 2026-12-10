def video_reader_process(video_path, frame_queue, shutdown_event, max_queue_size=10):
    """Read frames from a video file, downscale, and enqueue them (loops at EOF)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[video_reader] Failed to open {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    period = 1.0 / fps if fps > 0 else 1.0 / 30.0
    try:
        while not shutdown_event.is_set():
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            try:
                frame_queue.put_nowait(_downscale(frame))
            except queue.Full:
                pass
            time.sleep(period)
    finally:
        cap.release()
