def video_reader_process(video_path, frame_queue, shutdown_event, max_queue_size=10):
    """Read video frames and enqueue them (loops at EOF)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Video Reader ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_delay = 1.0 / fps if fps > 0 else 1.0 / 30.0

    while not shutdown_event.is_set():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if shutdown_event.is_set():
            break
        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass
        except (BrokenPipeError, EOFError, OSError) as e:
            print(f"[Video Reader] Output queue closed: {e}. Stopping video reader.")
            break
        except Exception as e:
            print(f"[Video Reader] Unexpected put error: {e}. Stopping video reader.")
            break
        time.sleep(frame_delay)

    cap.release()
