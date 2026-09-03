from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from vision_pipeline import DATA
from rousseau_vlm import analyze_rousseau, generate_rousseau_report, local_rousseau_report


ROOT = Path(__file__).resolve().parent
load_dotenv(Path.home() / "Desktop" / ".env")

st.set_page_config(page_title="Vollard Lens", page_icon="🎨", layout="wide")
st.markdown("""
<style>
:root{--met-red:#e4002b;--met-black:#111;--met-gray:#5b5b5b;--met-line:#d2d2d2;--met-paper:#fff;--met-soft:#f4f4f2}
.stApp{background:var(--met-paper);color:var(--met-black)}
.block-container{max-width:1280px;padding:0 2.2rem 5rem}
header[data-testid="stHeader"]{background:#fff;border-bottom:1px solid #e2e2e2}
[data-testid="stToolbar"]{right:1rem}
.met-top{margin:0 -2.2rem;background:var(--met-red);height:9px}
.museum-nav{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--met-black);padding:22px 0 18px;margin-bottom:52px}
.museum-mark{font:900 1.05rem/1 Arial,sans-serif;letter-spacing:.18em}.museum-mark b{color:var(--met-red)}
.museum-nav span{font-size:.78rem;letter-spacing:.11em;text-transform:uppercase;color:#444}
.hero{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(280px,.55fr);gap:54px;align-items:end;margin-bottom:56px}
.hero .overline{font:800 .72rem/1.2 Arial,sans-serif;letter-spacing:.18em;text-transform:uppercase;color:var(--met-red);margin-bottom:18px}
.hero h1{font-family:Georgia,'Times New Roman',serif;font-size:clamp(3.2rem,7vw,6.8rem);font-weight:400;line-height:.88;letter-spacing:-.065em;margin:0;color:#111}
.hero p{font-family:Georgia,'Times New Roman',serif;font-size:1.18rem;line-height:1.5;margin:0 0 .35rem;color:#333;border-left:4px solid var(--met-red);padding-left:20px}
.section-rule{border:0;border-top:1px solid var(--met-black);margin:24px 0 28px}
h1,h2,h3{color:var(--met-black)}
h2,h3{font-family:Georgia,'Times New Roman',serif!important;font-weight:400!important;letter-spacing:-.025em}
[data-testid="stFileUploader"]{background:#f7cddd;border-top:1px solid #b51f58;border-bottom:1px solid #d88eaa;padding:24px 20px}
[data-testid="stFileUploaderDropzone"]{background:#fff4f8;border:1px dashed #b51f58;border-radius:0}
[data-testid="stFileUploader"] label,[data-testid="stFileUploader"] small{color:#54142c!important}
[data-testid="stFileUploaderDropzone"] button{background:#b51f58!important;color:#fff!important;border:1px solid #b51f58!important;border-radius:0!important;font-weight:800!important}
[data-testid="stFileUploaderDropzone"] button:hover{background:#8f1645!important;border-color:#8f1645!important;color:#fff!important}
[data-testid="stImage"] img{border-radius:0}
.stButton>button,.stLinkButton>a{background:var(--met-red)!important;color:#fff!important;border:1px solid var(--met-red)!important;border-radius:0!important;font-weight:800!important;letter-spacing:.02em;min-height:46px}
.stButton>button:hover,.stLinkButton>a:hover{background:#b90023!important;border-color:#b90023!important}
[data-testid="stMetric"]{background:#fff;border-top:4px solid var(--met-red);border-bottom:1px solid var(--met-line);padding:18px 4px 16px}
[data-testid="stMetricLabel"]{font-size:.78rem;letter-spacing:.06em;text-transform:uppercase}
[data-testid="stMetricValue"]{font-family:Georgia,'Times New Roman',serif}
[data-testid="stAlert"]{border-radius:0;border-width:1px;border-left-width:5px}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p{color:#b90023!important;font-weight:700!important}
[data-testid="stProgress"]>div>div{background:var(--met-red)}
.low{color:#176f54}.medium{color:#a85b16}.high{color:var(--met-red)}
.collection-head{font:800 .72rem/1.2 Arial,sans-serif;letter-spacing:.16em;text-transform:uppercase;color:var(--met-red);margin-top:28px}
.museum-footer{margin-top:60px;padding:25px 0 0;border-top:1px solid #111;display:flex;justify-content:space-between;color:#555;font-size:.78rem;letter-spacing:.04em}
@media(max-width:760px){.block-container{padding:0 1rem 3rem}.met-top{margin:0 -1rem}.museum-nav{margin-bottom:34px}.hero{grid-template-columns:1fr;gap:24px}.hero h1{font-size:4rem}.museum-nav span{display:none}.museum-footer{display:block}}
</style>
<div class="met-top"></div>
<nav class="museum-nav"><div class="museum-mark"><b>V</b> VOLLARD LENS</div><span>Collection Intelligence · New York / Seoul</span></nav>
<section class="hero"><div><div class="overline">Henri Rousseau VLM · Prototype 02</div><h1>앙리 루소<br>시각 연구</h1></div><p>작품 이미지를 앙리 루소 공개 작품 10점과 비교해 시각적 거리, 유사 작품과 관찰 근거를 제시합니다.</p></section>
<hr class="section-rule">
""", unsafe_allow_html=True)

if not (DATA / "rousseau_features.npz").exists():
    st.error("앙리 루소 참조 DB가 아직 없습니다. `python build_rousseau_db.py`를 실행하세요.")
    st.stop()

st.markdown('<div class="collection-head">01 · Submit an artwork</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("검증할 작품 이미지를 업로드하세요", type=["jpg", "jpeg", "png", "webp"])
if not uploaded:
    st.info("정면에서 촬영한 고해상도 이미지가 좋습니다. 반사광·액자·기울어짐은 분석 결과에 영향을 줍니다.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
left, right = st.columns([1, 1.15], gap="large")
with left:
    st.image(image, caption="업로드 작품 · 분석 대상 이미지", width="stretch")
with right:
    st.markdown('<div class="collection-head">02 · Analysis request</div>', unsafe_allow_html=True)
    st.subheader("작품 분석 준비")
    use_gpt = st.toggle("VLM 이미지 해설 포함", value=True)
    st.caption("Upstage 무료 API → OpenRouter Upstage → OpenAI → MacBook 로컬 GLM-4.6V 순서로 자동 전환합니다.")
    run = st.button("앙리 루소 VLM 분석 시작", type="primary", width="stretch")

if run:
    with st.spinner("진품 참조군과 시각 특징을 비교하고 있습니다…"):
        result = analyze_rousseau(image)
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("참조군 시각 거리", f"{result['risk']}%")
    c2.metric("CLIP–ViT 거리", f"{result['clip_risk']}%")
    quantum = result.get("quantum", {
        "status": "error",
        "hardware_used": False,
        "error": "이전 분석 결과 형식이 감지되었습니다. 다시 검증을 실행해 주세요.",
    })
    if quantum.get("status") == "completed":
        c3.metric("IBM QPU 분석", "완료", help=f"{quantum['backend']} · Job {quantum['job_id']}")
    else:
        c3.metric("IBM QPU", "시간 초과" if quantum.get("status") == "timeout" else "오류")
    st.markdown(f"### <span class='{result['band']}'>{result['label']}</span>", unsafe_allow_html=True)
    st.progress(result["risk"] / 100)
    st.caption("수치가 높을수록 앙리 루소 공개 작품 10점의 시각적 분포와 다릅니다. 진품·가품 확률이나 작가 귀속 판정이 아닙니다.")
    if result.get("domain_warning"):
        st.warning(result["domain_warning"])
    if quantum.get("status") == "completed":
        st.success(f"실제 양자 하드웨어 분석 완료 · {quantum['backend']} · {quantum['elapsed']}초")
        st.markdown("#### Qiskit · IBM Quantum 이미지 특징 분석")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Mahalanobis 거리", quantum["mahalanobis"])
        q2.metric("측정 엔트로피", f"{quantum.get('shannon_entropy_bits', 0)} bit")
        q3.metric("측정 상태 수", quantum.get("unique_states", "—"))
        q4.metric("회로 깊이", quantum.get("circuit_depth", "—"))
        st.caption(
            f"Job {quantum['job_id']} · {quantum.get('logical_qubits', 4)} logical qubits · "
            f"{quantum.get('shots', 512)} shots · operations {quantum.get('circuit_operations', {})}"
        )
        expectations = quantum.get("expectations", [])
        errors = quantum.get("expectation_standard_errors", [None] * len(expectations))
        angles = quantum.get("image_feature_angles_rad", [None] * len(expectations))
        st.dataframe([
            {"큐비트":f"q{i}", "이미지 각도(rad)":angles[i] if i < len(angles) else None,
             "Pauli-Z 기대값":value, "표준오차":errors[i] if i < len(errors) else None,
             "P(|1⟩)":round((1-value)/2,4)}
            for i,value in enumerate(expectations)
        ], width="stretch", hide_index=True)
        states = quantum.get("top_measurement_states", [])
        if states:
            st.markdown("##### 주요 측정 비트열")
            st.bar_chart({row["state"]:row["probability"] for row in states})
        neighbors = quantum.get("rousseau_quantum_neighbors", [])
        if neighbors:
            st.markdown("##### 양자 특징 기준으로 가까운 앙리 루소 참조 작품")
            st.dataframe([
                {"순위":i, "작품":row["title"], "양자 유사도":f"{row['similarity']}%",
                 "유클리드 거리":row["distance"], "출처":row["source"]}
                for i,row in enumerate(neighbors,1)
            ], width="stretch", hide_index=True)
        with st.expander("사용한 Qiskit 특징 회로 보기"):
            st.code("""qc = QuantumCircuit(4)\nfor q, angle in enumerate(image_feature_angles):\n    qc.ry(angle, q)\nfor q in range(3):\n    qc.cx(q, q + 1)\nfor q, angle in enumerate(image_feature_angles):\n    qc.ry(angle * 0.5, q)\nqc.measure_all()\n\njob = SamplerV2(mode=backend).run([transpiled_qc], shots=512)""", language="python")
        st.caption("양자 측정값은 기술적 분석 결과만 제공하며 진품·가품 판정이나 통합 위험도에 사용하지 않습니다.")
    else:
        st.error(f"양자 분석 미반영: {quantum.get('error','알 수 없는 오류')} CLIP–ViT 결과만 통합 위험도에 사용했습니다.")

    tech1, tech2 = st.columns(2, gap="large")
    with tech1:
        st.subheader("ViT 패치 주목 영역")
        st.image(result["saliency"], width="stretch")
        st.caption("32×32 패치 단위의 색 대비·질감 현저성을 시각화한 설명 보조 지도입니다.")
    with tech2:
        st.subheader("BLIP · CLIP · YOLO")
        st.write(f"**BLIP 캡션:** {result['blip_caption']}")
        st.write(f"**CLIP 제로샷 화풍:** {result['top_style']} ({result['styles'][result['top_style']]}%)")
        labels = ", ".join(x["label"] for x in result["yolo"]["objects"]) or "탐지 객체 없음"
        st.write(f"**YOLO 구성 요소:** {labels}")

    st.subheader("가장 유사한 앙리 루소 공개 작품")
    cols = st.columns(5)
    for col, item in zip(cols, result["nearest"]):
        with col:
            local = DATA / item["image"]
            st.image(str(local), width="stretch")
            st.markdown(f"**{item['similarity']}%**")
            st.caption(f"{item['artist']}\n\n{item['title']} ({item['date']})")
            if item["object_url"]:
                st.link_button("작품 정보", item["object_url"], width="stretch")

    if use_gpt:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        with st.spinner("VLM이 이미지와 검색 근거를 함께 해석하고 있습니다…"):
            explanation, source = generate_rousseau_report(image, result, api_key)
        st.subheader("앙리 루소 VLM 연구 보고서")
        st.caption(f"응답 엔진 · {source}")
        st.write(explanation)
    else:
        st.subheader("로컬 근거 보고서")
        st.markdown(local_rousseau_report(result))

    st.warning("본 결과는 앙리 루소 작품 연구를 위한 시각 비교 자료이며 진품·가품 판정이나 작가 귀속 증명서가 아닙니다.")
    st.markdown('<footer class="museum-footer"><span>VOLLARD LENS · HENRI ROUSSEAU VLM</span><span>PUBLIC-DOMAIN / CC0 REFERENCE · 10 WORKS</span></footer>', unsafe_allow_html=True)
