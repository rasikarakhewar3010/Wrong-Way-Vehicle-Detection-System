# process_video.py (IoU tracker + frame skipping + direction)
import os
import cv2
import json
import numpy as np
from ultralytics import YOLO
import math

# -------------------- Utility / IoU tracker --------------------
def iou(boxA, boxB):
    # box = [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
    boxBArea = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
    union = boxAArea + boxBArea - interArea
    if union <= 0:
        return 0.0
    return interArea / union

class SimpleIoUTracker:
    def __init__(self, iou_threshold=0.5, max_age=120):
        self.next_id = 1
        self.tracks = {}  # id -> {bbox, score, class, last_seen, missed, centroids(list)}
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def update(self, detections, frame_idx):
        """
        detections: list of [x1,y1,x2,y2,score,class]
        returns: list of tracked items: dicts with keys: id, bbox, score, class
        Also maintains centroid history in self.tracks for direction calc.
        """
        results = []

        # quick case: no existing tracks -> create all detections
        if not self.tracks:
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                bbox = det[:4]
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                self.tracks[tid] = {
                    "bbox": bbox,
                    "score": float(det[4]),
                    "class": int(det[5]),
                    "last_seen": frame_idx,
                    "missed": 0,
                    "centroids": [(cx, cy)],
                    "areas": [ (bbox[2]-bbox[0])*(bbox[3]-bbox[1]) ]
                }
                results.append({"id": tid, "bbox": bbox, "score": float(det[4]), "class": int(det[5])})
            return results

        # compute best IoU match for each track
        matches = []
        for tid, t in self.tracks.items():
            best_iou = 0.0
            best_det_idx = None
            for di, det in enumerate(detections):
                bbox = det[:4]
                val = iou(t["bbox"], bbox)
                if val > best_iou:
                    best_iou = val
                    best_det_idx = di
            if best_det_idx is not None and best_iou >= self.iou_threshold:
                matches.append((tid, best_det_idx, best_iou))

        # greedy assignment by IoU desc
        matches.sort(key=lambda x: x[2], reverse=True)
        used_dets = set()
        used_tracks = set()
        for tid, di, val in matches:
            if di in used_dets or tid in used_tracks:
                continue
            det = detections[di]
            bbox = det[:4]
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            self.tracks[tid]["bbox"] = bbox
            self.tracks[tid]["score"] = float(det[4])
            self.tracks[tid]["class"] = int(det[5])
            self.tracks[tid]["last_seen"] = frame_idx
            self.tracks[tid]["missed"] = 0
            self.tracks[tid]["centroids"].append((cx, cy))
            self.tracks[tid]["areas"].append((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))
            # keep only last N history entries for memory
            if len(self.tracks[tid]["centroids"]) > 30:
                self.tracks[tid]["centroids"] = self.tracks[tid]["centroids"][-30:]
                self.tracks[tid]["areas"] = self.tracks[tid]["areas"][-30:]
            results.append({"id": tid, "bbox": bbox, "score": float(det[4]), "class": int(det[5])})
            used_dets.add(di)
            used_tracks.add(tid)

        # unmatched detections -> create new tracks
        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            bbox = det[:4]
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            self.tracks[tid] = {
                "bbox": bbox,
                "score": float(det[4]),
                "class": int(det[5]),
                "last_seen": frame_idx,
                "missed": 0,
                "centroids": [(cx, cy)],
                "areas": [ (bbox[2]-bbox[0])*(bbox[3]-bbox[1]) ]
            }
            results.append({"id": tid, "bbox": bbox, "score": float(det[4]), "class": int(det[5])})

        # increment missed for tracks not updated and remove old tracks
        to_delete = []
        for tid, t in list(self.tracks.items()):
            if t["last_seen"] != frame_idx:
                t["missed"] += 1
            if t["missed"] > self.max_age:
                to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        return results

# ---------------- Direction helper (uses centroid history + area trend) -------------
def compute_direction_from_history(centroids, areas):
    # centroids: list of (cx,cy), oldest->newest
    # areas: list of bbox areas oldest->newest
    if len(areas) < 6 or len(centroids) < 3:
        return "unknown"
    # area trend
    last_avg = np.mean(areas[-3:])
    prev_avg = np.mean(areas[-6:-3])
    if last_avg > prev_avg * 1.05:
        return "forward"
    if last_avg < prev_avg * 0.95:
        return "backward"
    # centroid x movement
    dx = centroids[-1][0] - centroids[-2][0]
    if abs(dx) > 5:
        return "left" if dx < 0 else "right"
    return "stationary"

# -------------------- Main processing function --------------------
def process_video(video_path, model_path, output_path,
                  det_interval=3, resize_imgsz=416, conf=0.18,
                  iou_threshold=0.45, max_age=120):
    """
    det_interval: run detection every N frames (1 => every frame)
    resize_imgsz: max side for detection resizing (faster smaller)
    conf: YOLO confidence threshold
    iou_threshold: IoU threshold for matching
    max_age: keep track for this many frames without detection
    """
    print(f"[INFO] process_video start: {video_path}")
    if not os.path.exists(video_path):
        raise FileNotFoundError("input video not found: " + video_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError("model not found: " + model_path)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # VideoWriter (mp4v) fallback handled like earlier - simple here
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w,h))
    if not writer.isOpened():
        alt = output_path.replace(".mp4", ".avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(alt, fourcc, fps, (w,h))
        actual_out = alt
    else:
        actual_out = output_path

    tracker = SimpleIoUTracker(iou_threshold=iou_threshold, max_age=max_age)
    per_object_history = {}  # id -> {'centroids':[], 'areas':[], 'class':cls}
    results_json = {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # optional detection resizing to speed up
        h0, w0 = frame.shape[:2]
        scale = 1.0
        in_frame = frame
        if resize_imgsz and max(w0, h0) > resize_imgsz:
            scale = resize_imgsz / max(w0, h0)
            new_w = int(w0 * scale)
            new_h = int(h0 * scale)
            in_frame = cv2.resize(frame, (new_w, new_h))

        detections = []
        if frame_idx % det_interval == 0:
            # run detection
            res = model.predict(source=in_frame, imgsz=resize_imgsz, conf=conf, verbose=False)[0]
            if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes):
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy()
                for box, sc, cls in zip(boxes, confs, clss):
                    x1, y1, x2, y2 = box
                    # scale back to original frame size
                    x1 = x1 / scale
                    y1 = y1 / scale
                    x2 = x2 / scale
                    y2 = y2 / scale
                    detections.append([float(x1), float(y1), float(x2), float(y2), float(sc), int(cls)])
        else:
            # no detections on this frame - pass empty detections -> tracker will keep existing tracks
            detections = []

        tracked = tracker.update(detections, frame_idx)

        # annotate frame and update per-object history & results
        for t in tracked:
            tid = t["id"]
            x1, y1, x2, y2 = t["bbox"]
            cls = t["class"]
            score = t["score"]

            # maintain history
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if tid not in per_object_history:
                per_object_history[tid] = {"centroids": [], "areas": [], "class": cls}
            per_object_history[tid]["centroids"].append((cx, cy))
            per_object_history[tid]["areas"].append((x2-x1)*(y2-y1))
            # cap history
            if len(per_object_history[tid]["centroids"]) > 40:
                per_object_history[tid]["centroids"] = per_object_history[tid]["centroids"][-40:]
                per_object_history[tid]["areas"] = per_object_history[tid]["areas"][-40:]

            direction = compute_direction_from_history(per_object_history[tid]["centroids"],
                                                       per_object_history[tid]["areas"])

            # draw box + label
            label = f"id:{tid} cls:{cls} {score:.2f} {direction}"
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, label, (int(x1), max(int(y1)-8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            # store JSON
            results_json.setdefault(str(tid), []).append({
                "frame": int(frame_idx),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "class": int(cls),
                "score": float(score),
                "direction": direction
            })

        # write annotated frame
        writer.write(frame)

    cap.release()
    writer.release()

    # save results JSON
    json_path = actual_out.replace(".mp4", "_results.json").replace(".avi", "_results.json")
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"[INFO] finished: frames={frame_idx}, video_out={actual_out}, json={json_path}")
    return actual_out, json_path

# simple CLI
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("usage: python process_video.py <video> <model> <out.mp4>")
    else:
        v, m, o = sys.argv[1:4]
        process_video(v, m, o)