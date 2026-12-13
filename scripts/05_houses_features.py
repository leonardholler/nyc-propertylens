"""Embed the four photos of every house in the public 535-house benchmark (Ahmed & Moustafa 2016)."""
from pathlib import Path
import numpy as np
from propertylens.features import Encoder, load

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "data" / "houses"
ROOMS = ["frontal", "kitchen", "bedroom", "bathroom"]
paths = [H / "raw" / f"{i}_{r}.jpg" for i in range(1, 536) for r in ROOMS]
imgs = [load(p) for p in paths]
for name in ["resnet18", "clip"]:
    f = Encoder(name).embed(imgs).reshape(535, 4, 512)
    np.save(H / f"feat_{name}.npy", f)
    print(name, f.shape)
