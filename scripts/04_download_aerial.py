"""Download one 256 m x 256 m NYS orthoimage (1024 px, ~0.25 m/px) per building, then cut the
80 m building crop and the full-view context crop at 224 px. Resumable."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from propertylens import aerial

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "data" / "images"
(IMG / "full").mkdir(parents=True, exist_ok=True)
(IMG / "building").mkdir(exist_ok=True)
(IMG / "context").mkdir(exist_ok=True)
b = pd.read_csv(ROOT / "data" / "processed" / "buildings.csv")

def job(row):
    bid = row.building_id
    out = IMG / "full" / f"{bid}.jpg"
    if out.exists() and (IMG / "context" / f"{bid}.jpg").exists():
        return "skip"
    try:
        im = aerial.fetch(row.lat, row.lon)
    except Exception as exc:
        return f"fail {bid} {exc}"
    im.save(out, quality=88)
    bd, cx = aerial.crops(im)
    bd.save(IMG / "building" / f"{bid}.jpg", quality=92)
    cx.save(IMG / "context" / f"{bid}.jpg", quality=92)
    return "ok"

workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
done = 0
with ThreadPoolExecutor(workers) as ex:
    for res in ex.map(job, b.itertuples()):
        done += 1
        if res.startswith("fail"):
            print(res, flush=True)
        if done % 250 == 0:
            print(done, "/", len(b), flush=True)
print("finished", flush=True)
