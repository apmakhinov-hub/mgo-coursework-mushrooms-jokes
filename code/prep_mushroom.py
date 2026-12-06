import pandas as pd, os, io, csv, json, hashlib
from PIL import Image, ImageOps
import numpy as np

SRC = r"C:\Users\apmak\AppData\Local\Temp\opencode\mushroom_ds"
OUT = r"C:\Users\apmak\AppData\Local\Temp\opencode\mushroom_dataset"
IMG_SIZE = 224
JPEG_Q = 82

os.makedirs(OUT, exist_ok=True)
for cls in ["edible", "poisonous"]:
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)

def ahash(img, size=8):
    g = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    return (a > a.mean()).flatten()

def hamming(a, b):
    return int(np.count_nonzero(a != b))

records = []
hashes = []
seen = 0
dups = 0

for split in ["train", "validation", "test"]:
    p = os.path.join(SRC, f"{split}-00000-of-00001.parquet")
    df = pd.read_parquet(p)
    for idx, row in df.iterrows():
        label = str(row["label"])
        cls = "edible" if label.endswith("_edible") else "poisonous"
        species = label.rsplit("_", 1)[0]
        img_obj = row["image"]
        try:
            raw = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            print("skip image", split, idx, e)
            continue
        w, h = im.size
        bbox = row["bbox"]
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except Exception:
            x1, y1, x2, y2 = 0, 0, w, h
        # pad 10%
        bw, bh = x2 - x1, y2 - y1
        if bw <= 5 or bh <= 5:
            x1, y1, x2, y2 = 0, 0, w, h
        else:
            x1 -= 0.10 * bw; x2 += 0.10 * bw
            y1 -= 0.10 * bh; y2 += 0.10 * bh
        x1 = max(0, min(w - 2, x1)); y1 = max(0, min(h - 2, y1))
        x2 = max(x1 + 2, min(w, x2)); y2 = max(y1 + 2, min(h, y2))
        crop = im.crop((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
        # pad to square to avoid geometric distortion
        crop = ImageOps.pad(crop, (max(crop.size), max(crop.size)), color=(0, 0, 0))
        crop = crop.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)

        hsh = ahash(crop)
        if any(hamming(hsh, prev) <= 4 for prev in hashes):
            dups += 1
            continue
        hashes.append(hsh)

        seen += 1
        fname = f"{cls}_{seen:05d}.jpg"
        crop.save(os.path.join(OUT, cls, fname), "JPEG", quality=JPEG_Q, optimize=True, progressive=True)
        records.append({
            "file": f"{cls}/{fname}",
            "class": cls,
            "species": species,
            "source_split": split,
            "orig_label": label,
            "orig_size": f"{w}x{h}",
            "bbox": f"{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}",
        })

with open(os.path.join(OUT, "metadata.csv"), "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    wr.writeheader()
    wr.writerows(records)

print("saved", len(records), "dups", dups)
from collections import Counter
print(Counter(r["class"] for r in records))
print(Counter(r["species"] for r in records))

total = 0
for root, dirs, files in os.walk(OUT):
    for fn in files:
        total += os.path.getsize(os.path.join(root, fn))
print("total bytes", total, "MB", round(total / 1024 / 1024, 2))
