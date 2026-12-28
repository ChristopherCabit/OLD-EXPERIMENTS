#!/usr/bin/env python3
"""Generate assets/models/sample_robot.glb: a small multi-part robot (7 sections,
3 materials) used as the bundled sample model for import tests."""
import json, struct, os, math

def box(sx, sy, sz, ox=0.0, oy=0.0, oz=0.0):
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ]
    pos, nrm, idx = [], [], []
    for n, u, v in faces:
        h = (hx, hy, hz)
        hu = abs(u[0]) * hx + abs(u[1]) * hy + abs(u[2]) * hz
        hv = abs(v[0]) * hx + abs(v[1]) * hy + abs(v[2]) * hz
        hn = abs(n[0]) * hx + abs(n[1]) * hy + abs(n[2]) * hz
        base = len(pos) // 3
        for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            x = n[0] * hn + u[0] * su * hu + v[0] * sv * hv + ox
            y = n[1] * hn + u[1] * su * hu + v[1] * sv * hv + oy
            z = n[2] * hn + u[2] * su * hu + v[2] * sv * hv + oz
            pos += [x, y, z]
            nrm += list(n)
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return pos, nrm, idx

def merge(*parts):
    P, N, I = [], [], []
    for pos, nrm, idx in parts:
        base = len(P) // 3
        P += pos
        N += nrm
        I += [i + base for i in idx]
    return P, N, I

# Parts (size, position relative to the part origin) - all in metres.
parts = [
    ("Torso",   (0.90, 0.95, 0.50), 0),      # material 0 (blue metal)
    ("Head",    (0.62, 0.52, 0.52), 1),      # material 1 (cream)
    ("Visor",   (0.46, 0.16, 0.06), 2),      # material 2 (orange accent)
    ("Arm L",   (0.22, 0.80, 0.24), 0),
    ("Arm R",   (0.22, 0.80, 0.24), 0),
    ("Leg L",   (0.28, 0.72, 0.30), 1),
    ("Leg R",   (0.28, 0.72, 0.30), 1),
    ("Antenna", (0.06, 0.30, 0.06), 2),
]
# Node translations so it stands on y=0 (total height ~2.4 m -> fits the room).
placements = {
    "Torso":   ((0.0, 1.45, 0.0), None),
    "Head":    ((0.0, 2.24, 0.0), None),
    "Visor":   ((0.0, 2.30, 0.27), None),
    "Arm L":   ((-0.63, 1.30, 0.0), (0.0, 0.0, math.radians(-10))),
    "Arm R":   ((0.63, 1.30, 0.0), (0.0, 0.0, math.radians(10))),
    "Leg L":   ((-0.25, 0.48, 0.0), None),
    "Leg R":   ((0.25, 0.48, 0.0), None),
    "Antenna": ((0.18, 2.66, 0.0), None),
}
colors = [
    (0.22, 0.45, 0.72, 1.0),
    (0.85, 0.80, 0.70, 1.0),
    (0.95, 0.48, 0.12, 1.0),
]

bin_data = bytearray()
buffer_views = []
accessors = []
meshes = []
nodes = []
materials = []
for c in colors:
    materials.append({
        "name": "mat",
        "pbrMetallicRoughness": {
            "baseColorFactor": list(c),
            "metallicFactor": 0.1,
            "roughnessFactor": 0.6,
        },
    })

def add_view(data, target):
    while len(bin_data) % 4:
        bin_data.append(0)
    off = len(bin_data)
    bin_data.extend(data)
    buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
    return len(buffer_views) - 1

for name, (sx, sy, sz), mat in parts:
    pos, nrm, idx = box(sx, sy, sz)
    pos_b = struct.pack("<%df" % len(pos), *pos)
    nrm_b = struct.pack("<%df" % len(nrm), *nrm)
    idx_b = struct.pack("<%dH" % len(idx), *idx)
    vp = add_view(pos_b, 34962)
    vn = add_view(nrm_b, 34962)
    vi = add_view(idx_b, 34963)
    xs, ys, zs = pos[0::3], pos[1::3], pos[2::3]
    ap = len(accessors)
    accessors.append({
        "bufferView": vp, "componentType": 5126, "count": len(pos) // 3, "type": "VEC3",
        "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)],
    })
    accessors.append({"bufferView": vn, "componentType": 5126, "count": len(nrm) // 3, "type": "VEC3"})
    accessors.append({"bufferView": vi, "componentType": 5123, "count": len(idx), "type": "SCALAR"})
    meshes.append({
        "name": name,
        "primitives": [{
            "attributes": {"POSITION": ap, "NORMAL": ap + 1},
            "indices": ap + 2,
            "material": mat,
        }],
    })
    t, rot = placements[name]
    node = {"name": name, "mesh": len(meshes) - 1, "translation": list(t)}
    if rot is not None:
        # quaternion from euler z
        ax, ay, az = rot
        q = [math.sin(az / 2), 0.0, 0.0, math.cos(az / 2)]
        node["rotation"] = q
    nodes.append(node)

while len(bin_data) % 4:
    bin_data.append(0)

gltf = {
    "asset": {"version": "2.0", "generator": "mirage make_sample_glb.py"},
    "scene": 0,
    "scenes": [{"nodes": list(range(len(nodes)))}],
    "nodes": nodes,
    "meshes": meshes,
    "materials": materials,
    "accessors": accessors,
    "bufferViews": buffer_views,
    "buffers": [{"byteLength": len(bin_data)}],
}
json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf8")
while len(json_bytes) % 4:
    json_bytes += b" "
total = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
out = bytearray()
out += struct.pack("<III", 0x46546C67, 2, total)
out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
out += json_bytes
out += struct.pack("<II", len(bin_data), 0x004E4942)
out += bin_data

path = os.path.join(os.path.dirname(__file__), "..", "assets", "models", "sample_robot.glb")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "wb") as f:
    f.write(out)
print("wrote", os.path.normpath(path), len(out), "bytes;", len(meshes), "sections")
