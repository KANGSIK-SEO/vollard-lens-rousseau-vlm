from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def normalize_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1600, 1600))
    return image


def extract_features(image: Image.Image) -> np.ndarray:
    """Lightweight visual descriptor: color, luminance, edges, texture, layout."""
    rgb = np.asarray(normalize_image(image).resize((256, 256)), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    parts: list[np.ndarray] = []
    for channel in range(3):
        hist = cv2.calcHist([rgb], [channel], None, [16], [0, 256]).ravel()
        parts.append(hist / (hist.sum() + 1e-8))

    gray_hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).ravel()
    parts.append(gray_hist / (gray_hist.sum() + 1e-8))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    edge_hist, _ = np.histogram(angle, bins=12, range=(0, 360), weights=mag)
    parts.append(edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-8))

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    texture = np.array([
        gray.mean() / 255, gray.std() / 128, np.mean(np.abs(lap)) / 64,
        np.std(lap) / 128, mag.mean() / 128, mag.std() / 128,
        np.percentile(gray, 25) / 255, np.percentile(gray, 75) / 255,
    ], dtype=np.float32)
    parts.append(texture)

    small = cv2.resize(rgb, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    parts.append(small.ravel())

    vector = np.concatenate(parts).astype(np.float32)
    return vector / (np.linalg.norm(vector) + 1e-8)


def load_reference_db() -> tuple[np.ndarray, list[dict]]:
    npz_path = DATA / "reference_features.npz"
    manifest_path = DATA / "met_manifest.json"
    if not npz_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("Met 참조 DB가 없습니다. build_met_db.py를 먼저 실행하세요.")
    vectors = np.load(npz_path)["vectors"]
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    return vectors, records


def analyze(image: Image.Image) -> dict:
    vectors, records = load_reference_db()
    query = extract_features(image)
    similarities = vectors @ query
    nearest_idx = np.argsort(similarities)[::-1][:5]

    # A diverse museum set does not form one tight centroid. Compare a query's
    # nearest-neighbour distance with leave-one-out distances inside the set.
    reference_similarity = vectors @ vectors.T
    np.fill_diagonal(reference_similarity, -np.inf)
    reference_distances = 1 - np.max(reference_similarity, axis=1)
    query_distance = float(1 - np.max(similarities))
    p50 = float(np.percentile(reference_distances, 50))
    p95 = float(np.percentile(reference_distances, 95))
    spread = max(p95 - p50, 1e-6)
    anomaly_z = (query_distance - p50) / spread
    risk = float(np.clip(45 + anomaly_z * 35, 0, 100))

    if risk < 40:
        band, label = "low", "참조군과 시각적 유사성이 높음"
    elif risk < 70:
        band, label = "medium", "추가 전문가 검토 권장"
    else:
        band, label = "high", "참조군 대비 시각적 이상도가 높음"

    nearest = []
    for idx in nearest_idx:
        item = dict(records[int(idx)])
        item["similarity"] = round(float(similarities[int(idx)]) * 100, 1)
        nearest.append(item)

    return {
        "risk": round(risk, 1), "band": band, "label": label,
        "query_distance": round(query_distance, 4),
        "reference_p95": round(p95, 4), "nearest": nearest,
    }


def gpt_explanation(image: Image.Image, result: dict, api_key: str) -> str:
    buffer = io.BytesIO()
    normalize_image(image).save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    nearest = ", ".join(f"{x['title']} ({x['similarity']}%)" for x in result["nearest"][:3])
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": (
                "당신은 신중한 미술 시각분석 보조자입니다. 업로드 이미지를 관찰하고 한국어로 짧게 설명하세요. "
                "색채, 구도, 붓질처럼 사진에서 보이는 특징만 언급하세요. 진품/위작을 단정하거나 작가를 확정하지 마세요. "
                f"경량 이상탐지 위험도는 {result['risk']}%, 상태는 '{result['label']}'입니다. "
                f"Met 참조군 최근접 작품은 {nearest}입니다. ① 관찰 ② 참조군 비교 ③ 다음 검증 권고의 세 문단으로 작성하세요."
            )},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "low"},
        ]}],
        max_output_tokens=450,
    )
    return response.output_text
