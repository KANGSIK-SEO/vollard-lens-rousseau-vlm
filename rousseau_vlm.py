from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import chromadb
import numpy as np
from openai import OpenAI
from PIL import Image

from real_quantum import run_real_hardware
from vision_pipeline import DATA, blip_caption, clip_bundle, clip_embedding, normalized, patch_saliency, yolo_summary


ROUSSEAU_LABELS = [
    "a painting by Henri Rousseau with flat perspective, dense foliage and simplified forms",
    "a naive or primitivist painting inspired by Henri Rousseau",
    "a realistic academic oil painting",
    "an Impressionist painting with loose brushwork",
    "a modern digital image, poster or photograph",
]


def rousseau_style_scores(image: Image.Image):
    import torch
    processor, model = clip_bundle()
    inputs = processor(text=ROUSSEAU_LABELS, images=normalized(image), return_tensors="pt", padding=True).to(next(model.parameters()).device)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image[0].softmax(dim=0).detach().cpu().numpy()
    return {label:round(float(value)*100,1) for label,value in zip(ROUSSEAU_LABELS,probs)}


def analyze_rousseau(image: Image.Image):
    records = json.loads((DATA/"rousseau_manifest.json").read_text(encoding="utf-8"))
    refs = np.load(DATA/"rousseau_features.npz")["clip_vectors"]
    query = clip_embedding(image)
    client = chromadb.PersistentClient(path=str(DATA/"chroma"))
    collection = client.get_collection("henri_rousseau_authentic")
    raw = collection.query(query_embeddings=[query.tolist()], n_results=min(5,len(records)), include=["metadatas","distances"])
    nearest=[]
    for meta,dist in zip(raw["metadatas"][0],raw["distances"][0]):
        item=dict(meta); item["similarity"]=round((1-float(dist))*100,1); nearest.append(item)
    pairwise=refs@refs.T; np.fill_diagonal(pairwise,-np.inf)
    ref_dist=1-pairwise.max(axis=1); query_dist=float(1-(refs@query).max())
    p50,p95=np.percentile(ref_dist,[50,95]); risk=float(np.clip(45+(query_dist-p50)/max(p95-p50,1e-5)*35,0,100))
    styles=rousseau_style_scores(image); top=max(styles,key=styles.get)
    photo=styles.get("a modern digital image, poster or photograph",0)
    warning=("업로드 이미지를 회화보다 사진·포스터에 가깝게 인식했습니다. 작품 영역만 잘라 다시 분석하세요."
             if photo>=55 else None)
    quantum=run_real_hardware(image,timeout_seconds=30.0)
    return {"risk":round(risk,1),"band":"low" if risk<40 else "medium" if risk<70 else "high",
            "label":"앙리 루소 참조군과 가까움" if risk<40 else "앙리 루소 참조군과 부분적으로 다름" if risk<70 else "앙리 루소 참조군과 시각적 차이가 큼",
            "clip_risk":round(risk,1),"quantum":quantum,"nearest":nearest,"styles":styles,"top_style":top,
            "blip_caption":blip_caption(image),"yolo":yolo_summary(image),"saliency":patch_saliency(image),
            "reference_count":len(records),"domain_warning":warning}


def local_rousseau_report(result):
    works=", ".join(f"《{x['title']}》 {x['similarity']}%" for x in result["nearest"][:3])
    q=result.get("quantum",{})
    qtext=(f" IBM QPU에서는 Pauli-Z {q.get('expectations')}, 엔트로피 {q.get('shannon_entropy_bits')} bit를 측정했습니다."
           if q.get("status")=="completed" else " IBM QPU 측정은 제한 시간 안에 완료되지 않았습니다.")
    return (f"앙리 루소 전용 참조군 {result['reference_count']}점과 비교했습니다. BLIP 관찰은 ‘{result['blip_caption']}’, "
            f"CLIP 최상위 해석은 ‘{result['top_style']}’입니다. 가까운 작품은 {works}입니다. "
            f"{qtext} 이 결과는 시각적 유사도이며 작가 귀속이나 진품·가품 판정이 아닙니다.")


def gpt_rousseau_report(image:Image.Image,result:dict,api_key:str):
    buffer=io.BytesIO(); normalized(image).save(buffer,"JPEG",quality=88)
    encoded=base64.b64encode(buffer.getvalue()).decode("ascii")
    evidence="\n".join(f"- {x['source']}: {x['title']} ({x['date']}), {x['similarity']}%" for x in result["nearest"])
    prompt=f"""앙리 루소 연구 보조 VLM로서 한국어 보고서를 작성하세요. 작가 귀속이나 진품·가품을 단정하지 마세요.
BLIP 관찰: {result['blip_caption']}
앙리 루소 참조군 검색:\n{evidence}
CLIP 화풍 점수: {result['styles']}
Qiskit/IBM QPU 기술 분석: {result.get('quantum', {})}
① 루소 특유의 평면성·식물·윤곽·색면 관찰 ② 참조작과 공통점 ③ 차이 ④ 추가 조사 순서로 작성하세요."""
    client=OpenAI(api_key=api_key)
    response=client.responses.create(model="gpt-4.1-mini",input=[{"role":"user","content":[{"type":"input_text","text":prompt},{"type":"input_image","image_url":f"data:image/jpeg;base64,{encoded}","detail":"low"}]}],max_output_tokens=600)
    return response.output_text


def solar_evidence_prompt(result: dict) -> str:
    evidence = "\n".join(
        f"- {x['source']}: {x['title']} ({x['date']}), CLIP 유사도 {x['similarity']}%"
        for x in result["nearest"]
    )
    return f"""당신은 앙리 루소 작품 연구를 돕는 한국어 분석가입니다. 아래 비전 모델이 추출한 근거만 사용하세요. 보이지 않은 세부를 지어내거나 진품·가품 및 작가 귀속을 단정하지 마세요.
BLIP 이미지 관찰: {result['blip_caption']}
YOLO 객체: {result['yolo']}
CLIP 화풍 점수: {result['styles']}
앙리 루소 공개 참조 작품 10점 중 최근접 검색:\n{evidence}
Qiskit/IBM QPU 기술 분석: {result.get('quantum', {})}
다음 순서로 간결히 작성하세요: 1) 화면 관찰 2) 루소 참조작과 공통점 3) 차이점 4) 양자 측정의 제한적 기술 해석 5) 추가 확인 사항."""


def upstage_solar_report(result: dict, api_key: str) -> str:
    client = OpenAI(api_key=api_key, base_url="https://api.upstage.ai/v1", timeout=45.0)
    response = client.chat.completions.create(
        model=os.getenv("UPSTAGE_MODEL", "solar-pro3"),
        messages=[{"role":"user", "content":solar_evidence_prompt(result)}],
        temperature=0.2, max_tokens=700,
    )
    return response.choices[0].message.content


def openrouter_upstage_report(result: dict, api_key: str) -> str:
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1", timeout=45.0,
                    default_headers={"HTTP-Referer":"https://github.com/KANGSIK-SEO/vollard-lens-rousseau-vlm",
                                     "X-Title":"Vollard Lens"})
    response = client.chat.completions.create(
        model=os.getenv("OPENROUTER_UPSTAGE_MODEL", "upstage/solar-pro-3"),
        messages=[{"role":"user", "content":solar_evidence_prompt(result)}],
        temperature=0.2, max_tokens=700,
    )
    return response.choices[0].message.content


def local_glm_rousseau_report(image: Image.Image, result: dict):
    cli = Path("/opt/homebrew/bin/llama-cli")
    model = Path.home() / "models/glm-4.6v-flash/GLM-4.6V-Flash-Q4_K_M.gguf"
    mmproj = Path.home() / "models/glm-4.6v-flash/mmproj-F16.gguf"
    if not all(path.exists() for path in (cli, model, mmproj)):
        raise RuntimeError("MacBook 로컬 GLM-4.6V 모델 파일을 찾지 못했습니다.")
    evidence = "\n".join(f"- {x['title']} ({x['date']}): {x['similarity']}%" for x in result["nearest"])
    prompt = f"""당신은 앙리 루소 작품 연구를 돕는 한국어 VLM입니다. 이미지를 직접 관찰하고 아래 검색 근거와 함께 간결한 보고서를 작성하세요. 진품·가품이나 작가 귀속을 단정하지 마세요.
참조 작품 10점 중 유사 작품:\n{evidence}
CLIP 분류: {result['styles']}
BLIP 관찰: {result['blip_caption']}
Qiskit/IBM QPU 기술 분석: {result.get('quantum', {})}
구성: 1) 화면 관찰 2) 루소 작품과 공통점 3) 차이점 4) 양자 측정값의 제한적 기술 해석 5) 추가 확인 사항"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
            normalized(image).save(handle, "JPEG", quality=88)
            temp_path = handle.name
        completed = subprocess.run(
            [str(cli), "-m", str(model), "--mmproj", str(mmproj), "--image", temp_path,
             "-p", prompt, "-n", "600", "--temp", "0.2"],
            capture_output=True, text=True, timeout=180, check=True,
        )
        output = completed.stdout.strip()
        if not output:
            raise RuntimeError("로컬 VLM이 빈 응답을 반환했습니다.")
        return output
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def generate_rousseau_report(image: Image.Image, result: dict, api_key: str):
    upstage_key = os.getenv("UPSTAGE_API_KEY", "").strip()
    if upstage_key:
        try:
            return upstage_solar_report(result, upstage_key), "Upstage Solar 직접 API"
        except Exception:
            pass
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        try:
            return openrouter_upstage_report(result, openrouter_key), "OpenRouter · Upstage Solar"
        except Exception:
            pass
    if api_key:
        try:
            return gpt_rousseau_report(image, result, api_key), "OpenAI API"
        except Exception:
            pass
    try:
        return local_glm_rousseau_report(image, result), "MacBook 로컬 GLM-4.6V"
    except Exception:
        return local_rousseau_report(result), "로컬 규칙 기반 보고서"
