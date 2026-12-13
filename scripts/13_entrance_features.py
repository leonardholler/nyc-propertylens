"""CLIP embeddings of the selected entrance photos and the 50 pre-registered zero-shot description scores.
Output: data/processed/street_clip.npy (n_buildings, 512, NaN where no image) and street_prompt_scores.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
import open_clip
from propertylens.entrance_prompts import PROMPTS, TEMPLATE

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
P, IMG = ROOT / "data" / "processed", ROOT / "data" / "images" / "street"
b = pd.read_csv(P / "buildings.csv")
sel = pd.read_csv(P / "street_images.csv")
sel = sel[[(IMG / f"{i}.jpg").exists() for i in sel.image_id]]
model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tok = open_clip.get_tokenizer("ViT-B-32")
model.eval()

import math
HALF_FOV = math.radians(35)  # Amendment 1: assume a 70-degree horizontal field of view


def square(im, rel_angle=0.0):
    """Square crop of full image height, centred where the address appears in the frame."""
    w, h = im.size
    s = min(w, h)
    if rel_angle != rel_angle:  # NaN: centre
        rel_angle = 0.0
    cx = w / 2 + (w / 2) * math.tan(math.radians(rel_angle)) / math.tan(HALF_FOV)
    left = int(min(max(cx - s / 2, 0), w - s))
    return im.crop((left, (h - s) // 2, left + s, (h - s) // 2 + s))

emb = {}
ids = sel.image_id.tolist()
REL = dict(zip(sel.image_id, sel.rel_angle))
with torch.no_grad():
    for i in range(0, len(ids), 64):
        ims = [square(Image.open(IMG / f"{x}.jpg").convert("RGB"), REL[x]) for x in ids[i:i + 64]]
        x1 = torch.stack([pre(im) for im in ims])
        x2 = torch.stack([pre(ImageOps.mirror(im)) for im in ims])
        f = (model.encode_image(x1) + model.encode_image(x2)) / 2
        f = f / f.norm(dim=1, keepdim=True)
        for k, v in zip(ids[i:i + 64], f.numpy()):
            emb[k] = v
        print("embedded", i + len(ims), "of", len(ids), flush=True)
    T = model.encode_text(tok([TEMPLATE.format(p) for p in PROMPTS]))
    T = (T / T.norm(dim=1, keepdim=True)).numpy()

# building embedding = mean of its (up to 2) images, renormalised
B = np.full((len(b), 512), np.nan, np.float32)
bidx = {x: i for i, x in enumerate(b.building_id)}
for bid, grp in sel.groupby("building_id"):
    v = np.mean([emb[x] for x in grp.image_id], 0)
    B[bidx[bid]] = v / np.linalg.norm(v)
np.save(P / "street_clip.npy", B)
np.save(P / "street_text.npy", T)
scores = pd.DataFrame(B @ T.T, columns=[f"p{i:02d}" for i in range(len(PROMPTS))])
scores.insert(0, "building_id", b.building_id)
scores.to_csv(P / "street_prompt_scores.csv", index=False)
img_scores = pd.DataFrame(np.stack([emb[x] for x in ids]) @ T.T, columns=[f"p{i:02d}" for i in range(len(PROMPTS))])
img_scores.insert(0, "image_id", ids)
img_scores.to_csv(P / "street_image_prompt_scores.csv", index=False)
print("buildings with features:", int(np.isfinite(B[:, 0]).sum()))
