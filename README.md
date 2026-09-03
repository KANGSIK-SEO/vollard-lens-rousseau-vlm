# Vollard Lens — 앙리 루소 작품 연구 VLM

고객이 작품 이미지를 Streamlit에 업로드하면 앙리 루소의 공개 작품 10점과 비교해 시각적 거리, 유사 작품과 멀티모달 해설을 보여주는 교육용 연구 프로토타입입니다. 진품·가품 또는 작가 귀속을 판정하지 않습니다.

## 분석 흐름

1. Met Museum, Cleveland Museum of Art와 Wikimedia Commons에서 공개 작품 10점을 저장합니다.
2. CLIP의 ViT 백본과 Attention 구조로 512차원 이미지 임베딩을 만듭니다.
3. ChromaDB 벡터 검색과 코사인 유사도로 가까운 진품 5점을 찾습니다.
4. 고객 이미지를 IBM Quantum 실제 하드웨어에서 실행하고, 기존 QPU 진품 분포와의 Mahalanobis 거리를 계산합니다.
5. BLIP 이미지 캡션, CLIP 제로샷 화풍, YOLO 객체 신호와 ViT 패치 주목 영역을 생성합니다.
6. 양자 단계가 30초 안에 완료되지 않으면 작업 취소를 시도하고 오류로 분리하며 CLIP 결과로 대체하지 않습니다.
7. 비용 보호 라우터가 Upstage의 `solar-pro2`, `solar-pro3`만 허용하며, 실패하면 유료 클라우드 API를 호출하지 않고 MacBook 로컬 GLM-4.6V로 전환합니다.

## 실행

```bash
cd ~/Desktop/비전수업/art_authenticator_simple
../.venv/bin/python build_rousseau_db.py
../.venv/bin/streamlit run app.py --server.port 8503
```

브라우저에서 `http://localhost:8503`을 엽니다.

## 주의

이 서비스는 진품 여부를 확정하지 않습니다. 10점의 제한된 참조 이미지와 사진 기반 특징만 비교하는 MVP이며, 실제 감정에는 작품 이력, 재료 분석, 적외선·X-ray와 전문가 검토가 필요합니다.

## 선택적 API 설정

Desktop의 `.env`에 Upstage 키를 추가합니다. AI Initiative 무료 권한이 적용되는 Solar Pro 2/3 외 모델명은 코드에서 차단됩니다. OpenRouter와 OpenAI는 비용 보호 모드에서 호출하지 않습니다.

```dotenv
UPSTAGE_API_KEY=up_...
UPSTAGE_MODEL=solar-pro3
```

## 제출 산출물

- `docs/Vollard_Lens_최종프로젝트_3페이지.pptx`
- `docs/Vollard_Lens_최종프로젝트_3페이지.pdf`
