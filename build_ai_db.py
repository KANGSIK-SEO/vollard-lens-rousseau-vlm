from __future__ import annotations

import json

import chromadb
import numpy as np
from PIL import Image

from vision_pipeline import DATA, clip_embedding


def main() -> None:
    records = json.loads((DATA / "met_manifest.json").read_text(encoding="utf-8"))
    clip_vectors = []
    for index, record in enumerate(records, 1):
        image = Image.open(DATA / record["image"]).convert("RGB")
        clip_vectors.append(clip_embedding(image))
        print(f"[{index:02d}/{len(records)}] CLIP-ViT · {record['title']}")
    clip_vectors = np.stack(clip_vectors)
    np.savez_compressed(DATA / "ai_reference_features.npz",
                        clip_vectors=clip_vectors)

    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    try:
        client.delete_collection("met_authentic_30")
    except Exception:
        pass
    collection = client.create_collection("met_authentic_30", metadata={"hnsw:space":"cosine"})
    collection.add(
        ids=[str(r["object_id"]) for r in records], embeddings=clip_vectors.tolist(),
        metadatas=[{"title":r["title"], "artist":r["artist"], "date":r["date"],
                    "object_url":r["object_url"], "image":r["image"]} for r in records],
    )
    print(f"완료: CLIP-ViT + ChromaDB {collection.count()}점")


if __name__ == "__main__": main()
