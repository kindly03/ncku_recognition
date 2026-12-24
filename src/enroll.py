import os
import glob
import argparse
import yaml
import cv2
import numpy as np
import torch
from torchvision import transforms
from insightface.app import FaceAnalysis
from torchreid import models, utils


def l2_normalize(vec):
    norm = np.linalg.norm(vec)
    return vec / max(norm, 1e-12)


class FeatureExtractor:
    def __init__(self, reid_weights_path, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"

        # 1. Face Embedding Model (InsightFace ArcFace / buffalo_l)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.face_app = FaceAnalysis(name="buffalo_l", providers=providers)
        self.face_app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))

        # 2. Body Re-ID Model (OSNet-AIN x1.0 with MSMT17 weights)
        self.reid_model = models.build_model(
            name="osnet_ain_x1_0",
            num_classes=1,
            pretrained=False,
        )
        utils.load_pretrained_weights(self.reid_model, reid_weights_path)
        self.reid_model.to(self.device).eval()

        self.reid_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_face_embedding(self, bgr_image):
        faces = self.face_app.get(bgr_image)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return l2_normalize(largest.normed_embedding.astype(np.float32))

    @torch.no_grad()
    def extract_body_embedding(self, bgr_crop):
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = self.reid_transform(rgb).unsqueeze(0).to(self.device)
        feat = self.reid_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        return l2_normalize(feat)


def main():
    parser = argparse.ArgumentParser(description="Enroll target person face and full-body embeddings.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--refs", type=str, default=None, help="Override target_refs directory")
    parser.add_argument("--out", type=str, default=None, help="Override output .npz path")
    parser.add_argument("--weights", type=str, default=None, help="Override OSNet MSMT17 weights path")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    ref_root = args.refs or cfg["paths"]["target_refs_dir"]
    out_path = args.out or cfg["paths"]["embeddings_file"]
    reid_weights = args.weights or cfg["paths"]["reid_weights"]

    if not os.path.isdir(ref_root):
        raise FileNotFoundError(f"Target references folder not found: {ref_root}")

    extractor = FeatureExtractor(reid_weights_path=reid_weights, device="cuda")
    embeddings_to_save = {}

    person_dirs = sorted(
        d for d in os.listdir(ref_root)
        if os.path.isdir(os.path.join(ref_root, d))
    )

    for person_name in person_dirs:
        p_dir = os.path.join(ref_root, person_name)
        face_paths = sorted(glob.glob(os.path.join(p_dir, "face_*.*")))
        body_paths = sorted(glob.glob(os.path.join(p_dir, "body_*.*")))

        face_embs = []
        for p in face_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            emb = extractor.extract_face_embedding(img)
            if emb is not None:
                face_embs.append(emb)
                print(f"[{person_name} - Face] {p} -> {emb.shape}")
            else:
                print(f"[Warning] No face detected in {p}")

        body_embs = []
        for p in body_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            emb = extractor.extract_body_embedding(img)
            body_embs.append(emb)
            print(f"[{person_name} - Body] {p} -> {emb.shape}")

        if not face_embs or not body_embs:
            print(f"[Skipped] {person_name}: requires at least one valid face and body image.")
            continue

        embeddings_to_save[f"{person_name}__face"] = l2_normalize(np.mean(face_embs, axis=0))
        embeddings_to_save[f"{person_name}__body"] = l2_normalize(np.mean(body_embs, axis=0))

    if not embeddings_to_save:
        raise RuntimeError("No valid targets enrolled.")

    np.savez(out_path, **embeddings_to_save)
    print(f"\nSaved {len(embeddings_to_save) // 2} target(s) to {out_path}")


if __name__ == "__main__":
    main()