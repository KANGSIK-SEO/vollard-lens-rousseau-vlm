# Vollard Lens — Henri Rousseau Artwork Research VLM

An educational research prototype in which a customer uploads an artwork image to Streamlit, and the app compares it against 10 public-domain works by Henri Rousseau to show visual distance, similar works, and a multimodal explanation. It does not determine authenticity or author attribution.

## Analysis Flow

1. Store 10 public-domain works from the Met Museum, the Cleveland Museum of Art, and Wikimedia Commons.
2. Generate 512-dimensional image embeddings using CLIP's ViT backbone and attention structure.
3. Find the 5 nearest authentic works using ChromaDB vector search and cosine similarity.
4. Run the customer's image on real IBM Quantum hardware and compute the Mahalanobis distance to the existing QPU distribution of authentic works.
5. Generate a BLIP image caption, a CLIP zero-shot art-style classification, YOLO object signals, and ViT patch attention regions.
6. If the quantum step does not complete within 30 seconds, attempt to cancel the job and separate it out as an error, without falling back to the CLIP result.
7. A cost-protection router only allows Upstage's `solar-pro2` and `solar-pro3`; if it fails, it switches to a local MacBook GLM-4.6V instead of calling a paid cloud API.

## Running

```bash
cd ~/Desktop/비전수업/art_authenticator_simple
../.venv/bin/python build_rousseau_db.py
../.venv/bin/streamlit run app.py --server.port 8503
```

Open `http://localhost:8503` in your browser.

## Caution

This service does not determine authenticity with certainty. It is an MVP that compares only against 10 limited reference images and photo-based features; real authentication requires provenance history, material analysis, infrared/X-ray imaging, and expert review.

## Optional API Setup

Add the Upstage key to `.env` on the Desktop. Model names other than Solar Pro 2/3, which are covered by the AI Initiative's free allowance, are blocked in the code. OpenRouter and OpenAI are not called in cost-protection mode.

```dotenv
UPSTAGE_API_KEY=up_...
UPSTAGE_MODEL=solar-pro3
```

## Submission Deliverables

- `docs/Vollard_Lens_최종프로젝트_3페이지.pptx`
- `docs/Vollard_Lens_최종프로젝트_3페이지.pdf`
