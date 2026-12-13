"""Download a north-up NYS orthoimagery square centred on a point (public NYS ITS service)."""
import io
import math
import time
import urllib.parse
import urllib.request
from PIL import Image

SERVICE = "https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer/export"
R = 6378137.0


def mercator(lat, lon):
    x = math.radians(lon) * R
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
    return x, y


def fetch(lat, lon, ground_m=256, px=1024, retries=4):
    """Return a PIL RGB image covering ground_m x ground_m metres around (lat, lon)."""
    x, y = mercator(lat, lon)
    half = ground_m / 2 / math.cos(math.radians(lat))  # mercator units per ground metre
    params = {"bbox": f"{x-half},{y-half},{x+half},{y+half}", "bboxSR": 3857, "imageSR": 3857,
              "size": f"{px},{px}", "format": "jpg", "f": "image"}
    url = SERVICE + "?" + urllib.parse.urlencode(params)
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return Image.open(io.BytesIO(r.read())).convert("RGB")
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(2 ** a)


def crops(img, ground_m=256, building_m=80, out=224):
    """Building-scale centre crop and full neighbourhood-context view, both out x out."""
    px = img.size[0]
    c = px / 2
    h = px * building_m / ground_m / 2
    building = img.crop((c - h, c - h, c + h, c + h)).resize((out, out), Image.BICUBIC)
    context = img.resize((out, out), Image.BICUBIC)
    return building, context
