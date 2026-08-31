from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import chromadb
import numpy as np
import requests
from PIL import Image

from vision_pipeline import DATA, clip_embedding


MET = "https://collectionapi.metmuseum.org/public/collection/v1"
AIC = "https://api.artic.edu/api/v1"
COMMONS = "https://commons.wikimedia.org/w/api.php"
CLEVELAND = "https://openaccess-api.clevelandart.org/api/artworks/"
OUT = DATA / "rousseau_images"
MANIFEST = DATA / "rousseau_manifest.json"
HEADERS = {"User-Agent":"VollardLens-Educational-Research/1.0 (public-domain collection study)"}


def get_json(url: str, **params):
    response = requests.get(url, params=params, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def met_object(object_id: int):
    try:
        obj = get_json(f"{MET}/objects/{object_id}")
        artist = obj.get("artistDisplayName", "").strip().lower()
        if "henri rousseau" not in artist or "théodore" in artist or "theodore" in artist:
            return None
        image = obj.get("primaryImageSmall") or obj.get("primaryImage")
        if not image or not obj.get("isPublicDomain"):
            return None
        return {"id":f"met-{object_id}", "title":obj.get("title") or "Untitled",
                "artist":"Henri Rousseau", "date":obj.get("objectDate") or "",
                "source":"The Metropolitan Museum of Art", "object_url":obj.get("objectURL") or "",
                "image_url":image}
    except Exception:
        return None


def collect_met():
    search = get_json(f"{MET}/search", hasImages="true", q="Henri Rousseau")
    ids = search.get("objectIDs") or []
    records = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(met_object, object_id) for object_id in ids]
        for future in as_completed(futures):
            item = future.result()
            if item: records.append(item)
    return records


def collect_aic():
    payload = get_json(f"{AIC}/artworks/search", q="Henri Rousseau", limit=100,
                       fields="id,title,artist_display,artist_title,image_id,date_display,is_public_domain")
    records = []
    for obj in payload.get("data", []):
        artist = (obj.get("artist_title") or obj.get("artist_display") or "").strip()
        if artist.lower() != "henri rousseau" or not obj.get("is_public_domain") or not obj.get("image_id"):
            continue
        image_url = f"https://www.artic.edu/iiif/2/{obj['image_id']}/full/843,/0/default.jpg"
        records.append({"id":f"aic-{obj['id']}", "title":obj.get("title") or "Untitled",
                        "artist":"Henri Rousseau", "date":obj.get("date_display") or "",
                        "source":"Art Institute of Chicago",
                        "object_url":f"https://www.artic.edu/artworks/{obj['id']}", "image_url":image_url})
    return records


def collect_cleveland():
    payload = get_json(CLEVELAND, artists="Henri Rousseau", limit=20)
    records = []
    for obj in payload.get("data", []):
        image = (obj.get("images") or {}).get("web") or {}
        creators = " ".join(x.get("description", "") for x in obj.get("creators", []))
        if "Henri Rousseau" not in creators or obj.get("share_license_status") != "CC0" or not image.get("url"):
            continue
        records.append({"id":f"cleveland-{obj['id']}", "title":obj.get("title") or "Untitled",
                        "artist":"Henri Rousseau", "date":obj.get("creation_date") or "",
                        "source":"Cleveland Museum of Art · CC0",
                        "object_url":obj.get("url") or "", "image_url":image["url"]})
    return records


def collect_commons():
    payload = get_json(
        COMMONS, action="query", format="json", generator="categorymembers",
        gcmtitle="Category:Paintings by Henri Rousseau", gcmtype="file", gcmlimit="100",
        prop="imageinfo", iiprop="url|extmetadata", iiurlwidth="1000",
    )
    records = []
    for page in (payload.get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        metadata = info.get("extmetadata") or {}
        license_name = (metadata.get("LicenseShortName") or {}).get("value", "")
        if "public domain" not in license_name.lower() and license_name not in {"PD-old", "CC0"}:
            continue
        filename = page.get("title", "").removeprefix("File:")
        title = Path(filename).stem.replace("_", " ")
        records.append({"id":f"commons-{page['pageid']}", "title":title,
                        "artist":"Henri Rousseau", "date":"",
                        "source":"Wikimedia Commons · Public Domain",
                        "object_url":info.get("descriptionurl") or "",
                        "image_url":info.get("thumburl") or info.get("url")})
    return records


def collect_commons_search():
    payload = get_json(
        COMMONS, action="query", format="json", generator="search",
        gsrsearch='"Henri Rousseau" filetype:bitmap', gsrnamespace="6", gsrlimit="100",
        prop="imageinfo", iiprop="url|extmetadata", iiurlwidth="1000",
    )
    records = []
    for page in (payload.get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        metadata = info.get("extmetadata") or {}
        license_name = (metadata.get("LicenseShortName") or {}).get("value", "")
        artist_text = ((metadata.get("Artist") or {}).get("value", "") + " " + page.get("title", "")).lower()
        if "henri rousseau" not in artist_text or "théodore rousseau" in artist_text or "theodore rousseau" in artist_text:
            continue
        if "public domain" not in license_name.lower() and license_name not in {"PD-old", "CC0"}:
            continue
        filename = page.get("title", "").removeprefix("File:")
        title = Path(filename).stem.replace("_", " ")
        records.append({"id":f"commons-{page['pageid']}", "title":title,
                        "artist":"Henri Rousseau", "date":"",
                        "source":"Wikimedia Commons · Public Domain",
                        "object_url":info.get("descriptionurl") or "",
                        "image_url":info.get("thumburl") or info.get("url")})
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = []
    for name, collector in [("Met", collect_met), ("Cleveland", collect_cleveland), ("AIC", collect_aic), ("Commons category", collect_commons), ("Commons search", collect_commons_search)]:
        try:
            found = collector(); candidates.extend(found)
            print(f"{name}: metadata {len(found)}점")
        except Exception as exc:
            print(f"{name}: metadata 수집 생략 ({exc})")
    seen, records, vectors = set(), [], []
    for item in candidates:
        if len(records) >= 10:
            break
        key = item["title"].casefold().strip()
        if key in seen: continue
        seen.add(key)
        try:
            response = requests.get(item.pop("image_url"), headers=HEADERS, timeout=40)
            response.raise_for_status()
            path = OUT / f"{item['id']}.jpg"
            path.write_bytes(response.content)
            image = Image.open(path).convert("RGB")
            item["image"] = str(path.relative_to(DATA))
            vectors.append(clip_embedding(image)); records.append(item)
            print(f"[{len(records):02d}] {item['source']} · {item['title']}")
        except Exception as exc:
            print(f"skip {item['id']}: {exc}")
    if len(records) < 2:
        fallback = {
            "met-437512.jpg": ("The Banks of the Bièvre near Bicêtre", "ca. 1908–09", "https://www.metmuseum.org/art/collection/search/437512"),
            "met-438822.jpg": ("The Repast of the Lion", "ca. 1907", "https://www.metmuseum.org/art/collection/search/438822"),
        }
        existing_ids = {x["id"] for x in records}
        for filename, (title, date, object_url) in fallback.items():
            path = OUT / filename
            item_id = path.stem
            if not path.exists() or item_id in existing_ids:
                continue
            image = Image.open(path).convert("RGB")
            records.append({"id":item_id, "title":title, "artist":"Henri Rousseau", "date":date,
                            "source":"The Metropolitan Museum of Art", "object_url":object_url,
                            "image":str(path.relative_to(DATA))})
            vectors.append(clip_embedding(image))
            print(f"[local] The Metropolitan Museum of Art · {title}")
    if len(records) < 2:
        raise RuntimeError(f"앙리 루소 참조 작품이 부족합니다: {len(records)}점")
    MANIFEST.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    matrix = np.stack(vectors)
    np.savez_compressed(DATA / "rousseau_features.npz", clip_vectors=matrix)
    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    try: client.delete_collection("henri_rousseau_authentic")
    except Exception: pass
    collection = client.create_collection("henri_rousseau_authentic", metadata={"hnsw:space":"cosine"})
    collection.add(ids=[x["id"] for x in records], embeddings=matrix.tolist(),
                   metadatas=[{k:x[k] for k in ["title","artist","date","source","object_url","image"]} for x in records])
    print(f"완료: 앙리 루소 전용 VLM 참조 DB {collection.count()}점")


if __name__ == "__main__": main()
