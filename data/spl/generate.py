"""Generates a small mobile-phone feature model for the SPL configuration example.

Fixed tree of 20 features (mandatory / optional / xor-alternative groups) loosely
modelled on the textbook "MobilePhone" feature model (Benavides et al.), plus a
handful of cross-tree requires/excludes constraints. Cost and user-value
attributes are assigned with a fixed seed. Writes data/spl/model.json.
"""
import json
import os
import random

random.seed(42)

# id, name, parent id (None = root), group type: root/mandatory/optional/xor
FEATURES = [
    (0,  "MobilePhone",   None, "root"),
    (1,  "Calls",         0,    "mandatory"),
    (2,  "Screen",        0,    "mandatory"),
    (3,  "BasicScreen",   2,    "xor"),
    (4,  "ColorScreen",   2,    "xor"),
    (5,  "HighResScreen", 2,    "xor"),
    (6,  "Media",         0,    "optional"),
    (7,  "Camera",        6,    "optional"),
    (8,  "MP3Player",     6,    "optional"),
    (9,  "Radio",         6,    "optional"),
    (10, "Connectivity",  0,    "optional"),
    (11, "WiFi",          10,   "optional"),
    (12, "Bluetooth",     10,   "optional"),
    (13, "Infrared",      10,   "optional"),
    (14, "GPS",           0,    "optional"),
    (15, "Navigation",    14,   "optional"),
    (16, "Games",         0,    "optional"),
    (17, "AppStore",      0,    "optional"),
    (18, "CloudSync",     17,   "optional"),
    (19, "BatterySaver",  0,    "optional"),
]

# cross-tree constraints between features in different subtrees
CONSTRAINTS = [
    {"type": "requires", "from": 5,  "to": 7},   # HighResScreen requires Camera
    {"type": "requires", "from": 15, "to": 11},  # Navigation requires WiFi
    {"type": "requires", "from": 18, "to": 11},  # CloudSync requires WiFi
    {"type": "excludes", "from": 16, "to": 19},  # Games excludes BatterySaver
]

features = []
for fid, name, parent, ftype in FEATURES:
    if ftype == "root":
        cost, value = 0, 0
    else:
        cost, value = random.randint(1, 10), random.randint(1, 10)
    features.append({"id": fid, "name": name, "parent": parent, "type": ftype,
                      "cost": cost, "value": value})

model = {"features": features, "constraints": CONSTRAINTS}

outpath = os.path.join(os.path.dirname(__file__), "model.json")
with open(outpath, "w") as f:
    json.dump(model, f, indent=2)

print(f"{len(features)} features, {len(CONSTRAINTS)} cross-tree constraints -> {outpath}")
