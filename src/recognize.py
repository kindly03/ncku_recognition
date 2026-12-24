import os
import time
import json
import argparse
import threading
import collections
import yaml
import cv2
import numpy as np
from ultralytics import YOLO
from enroll import FeatureExtractor


class LatestFrameStream:
    def __init__(self, source):
        # Allow webcam integer index (e.g. "0") or stream URL
        src = int(source) if isinstance(source, str) and source.isdigit() else source
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.ret = False
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def load_targets(npz_path):
    data = np.load(npz_path)
    targets = {}
    for key in data.files:
        name, kind = key.rsplit("__", 1)
        targets.setdefault(name, {})[kind] = data[key].astype(np.float32)
    return targets


def associate_faces_to_persons(person_boxes, face_boxes):
    tracks = [{"person_box": p_box, "face_box": None} for p_box in person_boxes]
    for f_box in face_boxes:
        fx1, fy1, fx2, fy2, f_score = f_box
        fcx, fcy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)

        best_idx = None
        best_area = float("inf")
        for idx, tr in enumerate(tracks):
            px1, py1, px2, py2, _ = tr["person_box"]
            if px1 <= fcx <= px2 and py1 <= fcy <= (py1 + 0.6 * (py2 - py1)):
                area = (px2 - px1) * (py2 - py1)
                if area < best_area:
                    best_area = area
                    best_idx = idx

        if best_idx is not None:
            existing = tracks[best_idx]["face_box"]
            if existing is None or f_score > existing[4]:
                tracks[best_idx]["face_box"] = f_box
    return tracks


def safe_crop(frame, box, pad_ratio=0.05):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    x1 = max(0, int(x1) - px)
    y1 = max(0, int(y1) - py)
    x2 = min(w, int(x2) + px)
    y2 = min(h, int(y2) + py)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def match_identity(face_emb, body_emb, targets, face_thresh, body_thresh):
    """
    Face matches take priority over body-only matches so a clear face detection
    is never outranked by a background person facing away.
    """
    best_face = ("Unknown", 0.0, -1.0, -1.0, "none")
    best_body = ("Unknown", 0.0, -1.0, -1.0, "none")

    for name, refs in targets.items():
        face_sim = float(np.dot(face_emb, refs["face"])) if face_emb is not None else None
        body_sim = float(np.dot(body_emb, refs["body"])) if body_emb is not None else None

        f_val = face_sim if face_sim is not None else -1.0
        b_val = body_sim if body_sim is not None else -1.0

        if face_sim is not None and face_sim >= face_thresh and face_sim > best_face[1]:
            best_face = (name, face_sim, f_val, b_val, "face")

        if body_sim is not None and body_sim >= body_thresh and body_sim > best_body[1]:
            best_body = (name, body_sim, f_val, b_val, "body")

    return best_face if best_face[0] != "Unknown" else best_body


def main():
    parser = argparse.ArgumentParser(description="Loop B: Real-time Target Person Recognition")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--source", type=str, default=None, help="Stream URL or webcam index")
    parser.add_argument("--targets", type=str, default=None, help="Path to target_embeddings.npz")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV preview window")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    source = args.source or cfg["stream"]["source"]
    targets_path = args.targets or cfg["paths"]["embeddings_file"]
    det_cfg = cfg["detection"]
    match_cfg = cfg["matching"]
    smooth_cfg = cfg["smoothing"]

    targets = load_targets(targets_path)
    print(f"Loaded targets: {list(targets.keys())}")

    person_model = YOLO(cfg["paths"]["yolo_weights"])
    face_detector = cv2.FaceDetectorYN.create(
        cfg["paths"]["yunet_weights"],
        "",
        (1280, 720),
        score_threshold=det_cfg["face_score_threshold"],
        nms_threshold=det_cfg["face_nms_threshold"],
        top_k=50,
    )
    extractor = FeatureExtractor(reid_weights_path=cfg["paths"]["reid_weights"], device="cuda")
    stream = LatestFrameStream(source)

    history_len = smooth_cfg["history_len"]
    confirm_hits = smooth_cfg["confirm_hits"]
    hit_history = {name: collections.deque(maxlen=history_len) for name in targets}

    prev_time = time.time()
    last_log_time = 0.0

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            face_detector.setInputSize((w, h))

            # 1. Person detection (YOLO11)
            results = person_model.predict(
                frame, classes=[0], conf=det_cfg["person_conf"], verbose=False
            )[0]
            person_boxes = []
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                if (x2 - x1) >= det_cfg["min_person_w"] and (y2 - y1) >= det_cfg["min_person_h"]:
                    person_boxes.append((x1, y1, x2, y2, float(box.conf[0])))

            # 2. Face detection (YuNet)
            _, faces = face_detector.detect(frame)
            face_boxes = []
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh = f[:4]
                    if fw >= det_cfg["min_face_size"] and fh >= det_cfg["min_face_size"]:
                        face_boxes.append((fx, fy, fx + fw, fy + fh, float(f[-1])))

            # 3. Crop, extract embeddings, and match
            detections = associate_faces_to_persons(person_boxes, face_boxes)
            seen_this_frame = set()
            confirmed_payload = {
                "target_found": False,
                "target_name": None,
                "confidence": 0.0,
                "bbox_center_x": None,
                "source": "none",
            }

            vis = None if args.headless else frame.copy()
            for det in detections:
                p_box = det["person_box"]
                f_box = det["face_box"]

                p_crop = safe_crop(frame, p_box, pad_ratio=0.02)
                body_emb = extractor.extract_body_embedding(p_crop) if p_crop is not None else None

                face_emb = None
                if f_box is not None:
                    f_crop = safe_crop(frame, f_box, pad_ratio=0.35)
                    if f_crop is not None:
                        face_emb = extractor.extract_face_embedding(f_crop)

                name, score, f_sim, b_sim, src = match_identity(
                    face_emb,
                    body_emb,
                    targets,
                    match_cfg["face_threshold"],
                    match_cfg["body_threshold"],
                )
                is_known = name != "Unknown"
                if is_known:
                    seen_this_frame.add(name)

                px1, py1, px2, py2, _ = [int(v) for v in p_box]
                if is_known and sum(hit_history[name]) + 1 >= confirm_hits:
                    if score > confirmed_payload["confidence"]:
                        confirmed_payload = {
                            "target_found": True,
                            "target_name": name,
                            "confidence": round(score, 3),
                            "bbox_center_x": round((0.5 * (px1 + px2)) / w, 3),
                            "source": src,
                        }

                if vis is not None:
                    color = (0, 255, 0) if is_known else (0, 140, 255)
                    cv2.rectangle(vis, (px1, py1), (px2, py2), color, 2)
                    label = f"{name} {score:.2f} [{src}]"
                    if f_sim >= 0:
                        label += f" F:{f_sim:.2f}"
                    if b_sim >= 0:
                        label += f" B:{b_sim:.2f}"
                    cv2.putText(
                        vis, label, (px1, max(24, py1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                    )
                    if f_box is not None:
                        fx1, fy1, fx2, fy2, _ = [int(v) for v in f_box]
                        cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), color, 1)

            for name in targets:
                hit_history[name].append(1 if name in seen_this_frame else 0)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            if now - last_log_time >= 1.0:
                print(json.dumps(confirmed_payload), flush=True)
                last_log_time = now

            if vis is not None:
                status_text = (
                    f"TARGET CONFIRMED: {confirmed_payload['target_name']} ({confirmed_payload['confidence']:.2f})"
                    if confirmed_payload["target_found"]
                    else "SEARCHING..."
                )
                status_color = (0, 255, 0) if confirmed_payload["target_found"] else (0, 200, 255)
                cv2.putText(vis, status_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
                cv2.putText(vis, f"FPS: {fps:.1f}", (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Loop B: Target Person Recognition", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()