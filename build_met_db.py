from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from analysis import DATA, extract_features


API = "https://collectionapi.metmuseum.org/public/collection/v1"
IMAGE_DIR = DATA / "met_images"
TARGET = 30


def get_json(url: str, **params) -> dict:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    search = get_json(f"{API}/search", hasImages="true", q="Impressionism")
    object_ids = search.get("objectIDs") or []
    records, vectors = [], []

    for object_id in object_ids:
        if len(records) >= TARGET:
            break
        try:
            obj = get_json(f"{API}/objects/{object_id}")
            image_url = obj.get("primaryImageSmall") or obj.get("primaryImage")
            if not image_url or not obj.get("isPublicDomain"):
                continue
            raw = requests.get(image_url, timeout=40)
            raw.raise_for_status()
            suffix = ".jpg"
            path = IMAGE_DIR / f"met_{object_id}{suffix}"
            path.write_bytes(raw.content)
            image = Image.open(path).convert("RGB")
            vectors.append(extract_features(image))
            records.append({
                "object_id": object_id,
                "title": obj.get("title") or "Untitled",
                "artist": obj.get("artistDisplayName") or "Unknown",
                "date": obj.get("objectDate") or "",
                "object_url": obj.get("objectURL") or "",
                "image": str(path.relative_to(DATA)),
            })
            print(f"[{len(records):02d}/{TARGET}] {records[-1]['artist']} — {records[-1]['title']}")
            time.sleep(0.08)
        except Exception as exc:
            print(f"skip {object_id}: {exc}")

    if len(records) != TARGET:
        raise RuntimeError(f"30점을 확보하지 못했습니다: {len(records)}점")
    (DATA / "met_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(DATA / "reference_features.npz", vectors=np.stack(vectors))
    print(f"완료: Met 진품 이미지 {len(records)}점")


if __name__ == "__main__":
    main()

