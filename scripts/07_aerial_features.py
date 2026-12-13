"""Embed the building and context crops of every building with frozen encoders.
Aerial views are averaged over four 90-degree rotations (orientation-free overhead imagery).
Output: data/processed/aerial_<backbone>.npy with shape (n_buildings, 2 views, 512)."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from propertylens.features import Encoder, load

ROOT = Path(__file__).resolve().parents[1]
P, IMG = ROOT / "data" / "processed", ROOT / "data" / "images"
b = pd.read_csv(P / "buildings.csv")
backbones = sys.argv[1:] or ["resnet18", "clip"]
for name in backbones:
    enc = Encoder(name)
    t = time.time()
    out = np.zeros((len(b), 2, 512), np.float32)
    for v, view in enumerate(["building", "context"]):
        for i in range(0, len(b), 256):
            ids = b.building_id.iloc[i:i + 256]
            out[i:i + len(ids), v] = enc.embed([load(IMG / view / f"{x}.jpg") for x in ids], rotations=4)
            print(name, view, i + len(ids), f"{time.time()-t:.0f}s", flush=True)
    np.save(P / f"aerial_{name}.npy", out)
