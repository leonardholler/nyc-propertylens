"""Parse a NYC condo apartment number into a floor estimate."""
import re


def parse_floor(apt, stories):
    """Return (floor or None, penthouse flag). Conservative: returns None when ambiguous."""
    if not isinstance(apt, str):
        return None, 0
    a = apt.strip().upper().replace("#", "").replace("APT", "").replace(" ", "")
    if not a:
        return None, 0
    if a.startswith("PH"):
        return (stories if stories and stories > 0 else None), 1
    if a.startswith(("TH", "GARDEN", "GDN", "G")) or a in ("GF", "GRD", "LOBBY"):
        return 1, 0
    m = re.match(r"^(\d+)([A-Z]+\d*)?$", a)
    if m:
        digits, suffix = m.group(1), m.group(2)
        n = int(digits)
        if suffix:                      # 4J, 34A, 12B -> leading digits are the floor
            floor = n
        elif len(digits) >= 3:          # 1203 -> 12, 502 -> 5
            floor = int(digits[:-2])
        else:                           # bare 1-2 digit numbers: floor only in small buildings
            floor = n if (stories and stories <= 8 and n <= stories) else None
    else:
        m2 = re.match(r"^([A-Z])(\d+)$", a)  # A12 style: letter then floor
        floor = int(m2.group(2)) if m2 else None
    if floor is not None and ((stories and stories > 0 and floor > stories + 2) or floor > 105):
        floor = None
    if floor == 0:
        floor = 1
    return floor, 0
