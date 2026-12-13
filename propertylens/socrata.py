"""Small helper for paged NYC Open Data (Socrata) queries."""
import json
import time
import urllib.parse
import urllib.request

BASE = "https://data.cityofnewyork.us/resource/{}.json"


def query(dataset, select=None, where=None, order=None, page=50000, max_rows=None, pause=0.5):
    rows, offset = [], 0
    while True:
        params = {"$limit": page, "$offset": offset}
        if select:
            params["$select"] = select
        if where:
            params["$where"] = where
        if order:
            params["$order"] = order
        url = BASE.format(dataset) + "?" + urllib.parse.urlencode(params)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    batch = json.load(r)
                break
            except Exception as exc:  # network hiccup: back off and retry
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < page or (max_rows and offset >= max_rows):
            return rows
        time.sleep(pause)
