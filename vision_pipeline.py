from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import chromadb
import cv2
import numpy as np
import torch
from openai import OpenAI
from PIL import Image, ImageOps
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)
from real_quantum import run_real_hardware


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CLIP_NAME = "openai/clip-vit-base-patch32"
BLIP_NAME = "Salesforce/blip-image-captioning-base"
STYLE_LABELS = [
    "an Impressionist oil painting with loose brushwork",
    "a Post-Impressionist painting with bold colors",
    "a realistic academic oil painting",
    "a watercolor painting",
    "a modern digital image or photograph",
    "a printed reproduction of a painting",
]


def normalized(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1600, 1600))
    return image


@lru_cache(maxsize=1)
def clip_bundle():
    processor = CLIPProcessor.from_pretrained(CLIP_NAME, local_files_only=True)
    model = CLIPModel.from_pretrained(CLIP_NAME, local_files_only=True).to(DEVICE).eval()
    return processor, model


@lru_cache(maxsize=1)
def blip_bundle():
    processor = BlipProcessor.from_pretrained(BLIP_NAME, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_NAME, local_files_only=True).to(DEVICE).eval()
    return processor, model


def clip_embedding(image: Image.Image) -> np.ndarray:
    processor, model = clip_bundle()
    inputs = processor(images=normalized(image), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.get_image_features(**inputs)
        feats = output if isinstance(output, torch.Tensor) else output.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats[0].detach().cpu().numpy().astype(np.float32)


def style_scores(image: Image.Image) -> dict[str, float]:
    processor, model = clip_bundle()
    inputs = processor(text=STYLE_LABELS, images=normalized(image), return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
        probs = logits.softmax(dim=0).detach().cpu().numpy()
    return {label: round(float(score) * 100, 1) for label, score in zip(STYLE_LABELS, probs)}


def blip_caption(image: Image.Image) -> str:
    processor, model = blip_bundle()
    inputs = processor(images=normalized(image), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=45, num_beams=3)
    return processor.decode(ids[0], skip_special_tokens=True)


def yolo_summary(image: Image.Image) -> dict:
    try:
        from ultralytics import YOLO
        weights = ROOT.parent / "art_authenticator" / "yolov8n.pt"
        model = YOLO(str(weights))
        result = model.predict(np.asarray(normalized(image)), verbose=False, imgsz=640)[0]
        found = []
        for box in result.boxes[:10]:
            found.append({"label": result.names[int(box.cls)], "confidence": round(float(box.conf), 2)})
        return {"count": len(found), "objects": found}
    except Exception as exc:
        return {"count": 0, "objects": [], "note": f"YOLO 보조 분석 생략: {type(exc).__name__}"}


def patch_saliency(image: Image.Image) -> Image.Image:
    """ViT-style 7×7 patch contrast map for interpretable salient regions."""
    rgb = np.asarray(normalized(image).resize((224, 224)), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    global_mean = lab.reshape(-1, 3).mean(axis=0)
    scores = np.zeros((7, 7), dtype=np.float32)
    for row in range(7):
        for col in range(7):
            patch = lab[row*32:(row+1)*32, col*32:(col+1)*32]
            contrast = np.linalg.norm(patch.reshape(-1, 3).mean(axis=0) - global_mean)
            texture = cv2.Laplacian(patch[..., 0], cv2.CV_32F).std()
            scores[row, col] = contrast + texture * .35
    scores = cv2.resize(scores, (224, 224), interpolation=cv2.INTER_CUBIC)
    scores = cv2.normalize(scores, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(scores, cv2.COLORMAP_TURBO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, .58, heat, .42, 0)
    return Image.fromarray(overlay)


def analyze(image: Image.Image) -> dict:
    manifest = json.loads((DATA / "met_manifest.json").read_text(encoding="utf-8"))
    database = np.load(DATA / "ai_reference_features.npz")
    clip_refs = database["clip_vectors"]
    query_clip = clip_embedding(image)

    # ChromaDB vector retrieval (same CLIP vectors, persistent DB).
    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    collection = client.get_collection("met_authentic_30")
    raw = collection.query(query_embeddings=[query_clip.tolist()], n_results=5,
                           include=["metadatas", "distances"])
    nearest = []
    for metadata, distance in zip(raw["metadatas"][0], raw["distances"][0]):
        item = dict(metadata)
        item["similarity"] = round((1 - float(distance)) * 100, 1)
        nearest.append(item)

    pairwise = clip_refs @ clip_refs.T
    np.fill_diagonal(pairwise, -np.inf)
    ref_clip_dist = 1 - pairwise.max(axis=1)
    clip_dist = float(1 - np.max(clip_refs @ query_clip))
    clip_p50, clip_p95 = np.percentile(ref_clip_dist, [50, 95])
    clip_risk = np.clip(45 + (clip_dist - clip_p50) / max(clip_p95-clip_p50, 1e-5) * 35, 0, 100)
    quantum = run_real_hardware(image, timeout_seconds=30.0)
    # IBM Quantum is reported as a separate technical measurement only.
    # It is intentionally excluded from authenticity/risk evaluation.
    risk = float(clip_risk)
    band = "low" if risk < 40 else "medium" if risk < 70 else "high"
    label = {"low":"참조군과 시각적 유사성이 높음", "medium":"추가 전문가 검토 권장", "high":"참조군 대비 이상도가 높음"}[band]
    styles = style_scores(image)
    caption = blip_caption(image)
    photo_score = styles.get("a modern digital image or photograph", 0.0)
    domain_warning = None
    if photo_score >= 55:
        domain_warning = (
            "CLIP이 업로드 이미지를 회화보다 사진·디지털 장면에 가깝게 인식했습니다. "
            "액자 밖 배경이나 사람·가구가 포함됐다면 작품 부분만 정면으로 잘라 다시 분석하세요. "
            "현재 위험도는 위작 신호가 아니라 참조군 부적합 신호로 해석해야 합니다."
        )
    return {"risk":round(risk,1), "band":band, "label":label,
            "clip_risk":round(float(clip_risk),1), "quantum":quantum,
            "clip_distance":round(clip_dist,4), "nearest":nearest,
            "styles":styles, "top_style":max(styles,key=styles.get),
            "blip_caption":caption, "yolo":yolo_summary(image),
            "saliency":patch_saliency(image), "reference_count":len(manifest),
            "domain_warning":domain_warning}


def local_explanation(result: dict) -> str:
    nearest = result["nearest"][:3]
    works = ", ".join(f"{x['artist']}의 《{x['title']}》({x['similarity']}%)" for x in nearest)
    objects = ", ".join(x["label"] for x in result["yolo"]["objects"]) or "뚜렷한 객체 없음"
    q = result["quantum"]
    q_text = (f"IBM QPU 분석 완료({q['backend']}, Mahalanobis {q['mahalanobis']}, Pauli-Z {q['expectations']})" if q.get("status") == "completed"
              else f"IBM QPU 미반영({q.get('error','오류')})")
    caution = result.get("domain_warning") or "업로드 이미지는 회화 참조군과 비교 가능한 입력으로 분석됐습니다."
    return (
        f"**로컬 분석 요약**  \n"
        f"BLIP은 이미지를 ‘{result['blip_caption']}’로 설명했고, YOLO는 {objects}을(를) 탐지했습니다. "
        f"CLIP의 최상위 분류는 ‘{result['top_style']}’입니다.  \n\n"
        f"**참조 검색**  \n가까운 Met 작품은 {works}입니다. {caution}  \n\n"
        f"**검증 상태**  \nCLIP–ViT 위험도 {result['clip_risk']}%, {q_text}. "
        "이 수치는 위작 확률이 아니며, 작품만 크롭한 재분석과 작품 이력·재료·안료·적외선/X-ray 검토가 필요합니다."
    )


def gpt_rag_explanation(image: Image.Image, result: dict, api_key: str) -> str:
    buffer = io.BytesIO(); normalized(image).save(buffer, "JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    evidence = "\n".join(f"- {x['artist']}, {x['title']} ({x['date']}), CLIP {x['similarity']}%" for x in result["nearest"])
    prompt = f"""미술품 검증 보조 보고서를 한국어로 작성하세요. 진품/위작을 단정하지 마세요.
BLIP 캡션: {result['blip_caption']}
CLIP-ViT 이상 위험도: {result['clip_risk']}%
IBM Quantum 실제 하드웨어 측정(진품·가품 판정에 사용하지 말 것): {result['quantum']}
CLIP 제로샷 화풍: {result['top_style']}
ChromaDB 검색 근거:\n{evidence}
YOLO 보조 객체: {result['yolo']['objects']}
① 육안 관찰 ② 검색 근거와 차이 ③ 불확실성 ④ 전문가·재료 분석 권고 순서로 간결히 작성하세요."""
    client = OpenAI(api_key=api_key)
    response = client.responses.create(model="gpt-4.1-mini", input=[{"role":"user","content":[
        {"type":"input_text","text":prompt},
        {"type":"input_image","image_url":f"data:image/jpeg;base64,{encoded}","detail":"low"}
    ]}], max_output_tokens=550)
    return response.output_text
