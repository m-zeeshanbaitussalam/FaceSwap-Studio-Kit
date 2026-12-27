"""Image quality auditing and perceptual-hash deduplication for face datasets."""
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class FrameScore:
    path: str
    width: int
    height: int
    blur_score: float
    brightness: float
    contrast: float
    clipped_ratio: float
    dhash: str
    quality_score: float
    issues: list


def compute_dhash(gray: np.ndarray, hash_size: int = 8) -> str:
    """Compute difference hash (hex string) for fast near-duplicate detection."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    hex_chars = []
    for i in range(0, len(bits), 4):
        nibble = (bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3]
        hex_chars.append(f"{nibble:x}")
    return "".join(hex_chars)


def hamming_distance(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def score_image(
    path: Path,
    min_dim: int = 256,
    min_blur: float = 60.0,
    min_brightness: float = 40.0,
    max_brightness: float = 215.0,
) -> FrameScore:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    dhash = compute_dhash(gray)

    issues = []
    if min(w, h) < min_dim:
        issues.append(f"low_res({w}x{h})")
    if blur < min_blur:
        issues.append(f"blurry({blur:.1f})")
    if brightness < min_brightness:
        issues.append(f"too_dark({brightness:.1f})")
    elif brightness > max_brightness:
        issues.append(f"overexposed({brightness:.1f})")
    if clipped > 0.25:
        issues.append(f"clipped_exposure({clipped*100:.0f}%)")

    # Weighted 0..100 score
    s_blur = min(1.0, blur / 250.0) * 45.0
    s_res = min(1.0, min(w, h) / 512.0) * 20.0
    s_exp = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0) * 20.0
    s_ctr = min(1.0, contrast / 64.0) * 15.0
    qscore = round(s_blur + s_res + s_exp + s_ctr, 1)

    return FrameScore(
        path=str(path),
        width=w,
        height=h,
        blur_score=round(blur, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        clipped_ratio=round(clipped, 4),
        dhash=dhash,
        quality_score=qscore,
        issues=issues,
    )


def find_duplicate_groups(scores: list, max_hamming: int = 5) -> list:
    """Cluster near-duplicate frames, keeping the highest-quality frame as leader."""
    ordered = sorted(scores, key=lambda s: s.quality_score, reverse=True)
    groups = []
    used = set()
    for i, leader in enumerate(ordered):
        if i in used:
            continue
        cluster = [leader.path]
        used.add(i)
        for j in range(i + 1, len(ordered)):
            if j in used:
                continue
            if hamming_distance(leader.dhash, ordered[j].dhash) <= max_hamming:
                cluster.append(ordered[j].path)
                used.add(j)
        if len(cluster) > 1:
            groups.append({"keep": leader.path, "duplicates": cluster[1:]})
    return groups


def audit_directory(
    folder: Path,
    min_dim: int = 256,
    min_blur: float = 60.0,
    max_hamming: int = 5,
) -> dict:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    scores = []
    unreadable = []
    for p in files:
        try:
            scores.append(score_image(p, min_dim=min_dim, min_blur=min_blur))
        except ValueError:
            unreadable.append(str(p))

    dup_groups = find_duplicate_groups(scores, max_hamming=max_hamming)
    dup_paths = {d for g in dup_groups for d in g["duplicates"]}
    flagged = [s for s in scores if s.issues]
    clean = [s for s in scores if not s.issues and s.path not in dup_paths]
    avg_q = round(sum(s.quality_score for s in scores) / len(scores), 1) if scores else 0.0

    if len(clean) >= 500:
        readiness = "excellent"
    elif len(clean) >= 150:
        readiness = "good"
    elif len(clean) >= 50:
        readiness = "minimal"
    else:
        readiness = "insufficient"

    return {
        "directory": str(root),
        "total_images": len(files),
        "scored_images": len(scores),
        "unreadable_images": unreadable,
        "clean_unique_count": len(clean),
        "flagged_count": len(flagged),
        "duplicate_count": len(dup_paths),
        "avg_quality_score": avg_q,
        "readiness": readiness,
        "duplicate_groups": dup_groups,
        "frames": [asdict(s) for s in scores],
    }
