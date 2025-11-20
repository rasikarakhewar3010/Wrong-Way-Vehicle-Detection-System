# debug_video_io.py
import cv2, os, sys
import numpy as np

# change these paths if needed
input_path = r"D:\project\backend\test\test_video.mp4"
out_path = r"D:\project\backend\outputs\processed_videos/debug_test_write.mp4"
processed_path = r"D:\project\backend\outputs\processed_videos\processed_test_video.mp4"

def inspect_video(path):
    print("=== Inspect:", path)
    if not os.path.exists(path):
        print("MISSING:", path)
        return None
    cap = cv2.VideoCapture(path)
    print("cap.isOpened:", cap.isOpened())
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    # decode fourcc to chars
    fourcc_str = "".join([chr((fourcc >> (8*i)) & 0xFF) for i in range(4)])
    print(f"fps={fps}, frames={frames}, size={w}x{h}, fourcc_int={fourcc}, fourcc_str='{fourcc_str}'")
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Could not read first frame from", path)
    else:
        print("first frame shape:", frame.shape)
        # write first frame image for visual check
        first_img = os.path.join(os.path.dirname(path), "debug_first_frame.jpg")
        cv2.imwrite(first_img, frame)
        print("Saved first_frame image to:", first_img, " size(bytes):", os.path.getsize(first_img))
    cap.release()
    return {"fps": fps, "frames": frames, "w": w, "h": h, "fourcc": fourcc_str}

def write_test_clip(in_path, out_path, nframes=5):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("Cannot open input for writing test clip.")
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or np.isnan(fps):
        print("Invalid fps from input:", fps, "-> using fallback 25.0")
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w == 0 or h == 0:
        # Try reading first frame to get size
        ret, f = cap.read()
        if not ret or f is None:
            print("Cannot read frame to determine size.")
            cap.release()
            return False
        h, w = f.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("Creating writer at", out_path, "fps:", fps, "size:", (w,h))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w,h))
    print("writer.isOpened():", writer.isOpened())
    written = 0
    while written < nframes:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    if os.path.exists(out_path):
        print("Wrote test clip:", out_path, "size(bytes):", os.path.getsize(out_path))
        return True
    else:
        print("Failed to write test clip (file not created).")
        return False

if __name__ == "__main__":
    print("== Checking original input video ==")
    inspect_video(input_path)
    print("\n== Checking processed output video (if exists) ==")
    inspect_video(processed_path)
    print("\n== Attempt writing a short test clip from input ==")
    ok = write_test_clip(input_path, out_path, nframes=8)
    print("\nDone. test_write_ok:", ok)
