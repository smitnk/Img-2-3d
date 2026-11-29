"""GLB reader / preview writer for the interactive part picker (numpy only, no Blender importer).

Reads a binary glTF EXACTLY like the app's viewer (viewer/GltfMesh.kt) so face indices agree on both sides:
  * nodes are visited depth first from the scene's root nodes (scene.nodes; no scene = every node, children included, like the viewer),
    children in the order of node.children; a node's mesh primitives in order;
  * only primitives with mode 4 (TRIANGLES) and a POSITION attribute count; a primitive without `indices` is read sequentially;
  * the node world matrix is applied, except for a node with a `skin` (identity, vertices already are in bind space);
  * face i = the i-th triangle of all those primitives concatenated (trailing indices that do not make a triangle are ignored).
"""
import json
import struct

import numpy as np

DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def split_glb(data):
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != 0x46546C67:
        raise ValueError("not a GLB file")
    off, js, binb = 12, None, b""
    while off + 8 <= len(data):
        ln, ty = struct.unpack_from("<II", data, off)
        body = data[off + 8:off + 8 + ln]
        if ty == 0x4E4F534A:
            js = json.loads(body.decode("utf-8"))
        elif ty == 0x004E4942:
            binb = bytes(body)
        off += 8 + ln + (-ln % 4)
    if js is None:
        raise ValueError("GLB has no JSON chunk")
    return js, binb


def _acc(js, binb, i, as_float=True):
    a = js["accessors"][i]
    comps, count, ct = NC[a["type"]], a["count"], a["componentType"]
    dt = np.dtype(DT[ct]).newbyteorder("<")
    if "bufferView" not in a:
        return np.zeros((count, comps), np.float32 if as_float else dt)
    v = js["bufferViews"][a["bufferView"]]
    size = dt.itemsize
    stride = v.get("byteStride", 0) or size * comps
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    if count == 0:
        return np.zeros((0, comps), np.float32 if as_float else dt)
    need = (count - 1) * stride + comps * size
    if start + need > len(binb):
        raise ValueError(f"accessor {i} exceeds the binary buffer")
    raw = np.frombuffer(binb, np.uint8, count=need, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, comps * size), strides=(stride, 1))
    out = np.ascontiguousarray(rows).view(dt).reshape(count, comps)
    if not as_float:
        return out
    out = out.astype(np.float32)
    if a.get("normalized", ct != 5126):  # the viewer's default (not the spec's)
        out = out / {5121: 255.0, 5123: 65535.0, 5120: 127.0, 5122: 32767.0}.get(ct, 1.0)
        if ct in (5120, 5122):
            out = np.maximum(out, -1.0)
    return out


def _local(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    t = node.get("translation", [0, 0, 0])
    qx, qy, qz, qw = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(s)[None, :]
    M[:3, 3] = t
    return M


def read_glb(path):
    """-> dict(js, bin, prims=[dict(pos (n,3) float64 world, uv (n,2)|None, tri (m,3) int64 local, material int|None, first_tri int)],
    v (V,3) float64, f (F,3) int64 (concatenated, global indices, GLB face order))."""
    data = open(path, "rb").read()
    js, binb = split_glb(data)
    nodes = js.get("nodes", [])
    scenes = js.get("scenes", [])
    sc = scenes[js.get("scene", 0)] if scenes else None
    roots = list(sc["nodes"]) if sc and "nodes" in sc else list(range(len(nodes)))
    prims = []

    def add_mesh(mesh, M):
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                continue
            pos = _acc(js, binb, prim["attributes"]["POSITION"]).astype(np.float64)
            n = len(pos)
            tri = _acc(js, binb, prim["indices"], False).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(n)
            tri = tri[:len(tri) // 3 * 3].reshape(-1, 3)
            if len(tri) and (tri.min() < 0 or tri.max() >= n):
                raise ValueError("index out of range")
            uv = _acc(js, binb, prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in prim["attributes"] else None
            pos = pos @ M[:3, :3].T + M[:3, 3]
            prims.append(dict(pos=pos, uv=uv, tri=tri, material=prim.get("material")))

    def visit(i, parent, depth):
        if depth > 64:
            return
        node = nodes[i]
        world = parent @ _local(node)
        if "mesh" in node:
            add_mesh(js["meshes"][node["mesh"]], np.eye(4) if "skin" in node else world)
        for c in node.get("children", []):
            visit(c, world, depth + 1)

    for r in roots:
        visit(r, np.eye(4), 0)
    if not any(len(p["tri"]) for p in prims):
        raise ValueError("GLB contains no triangles")
    base, ft, vs, fs = 0, 0, [], []
    for p in prims:
        p["first_tri"] = ft
        vs.append(p["pos"])
        fs.append(p["tri"] + base)
        base += len(p["pos"])
        ft += len(p["tri"])
    return dict(js=js, bin=binb, prims=prims, v=np.concatenate(vs), f=np.concatenate(fs))


def weld(v, f, rel=1e-7):
    """Weld coincident vertices, drop degenerate and duplicate faces, keep the order. -> v2, f2, keep (original face index of each f2 row)."""
    v = np.asarray(v, np.float64)
    diag = np.linalg.norm(v.max(0) - v.min(0)) + 1e-30
    q = np.round(v / (diag * rel)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    fw = inv[f]
    ok = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])
    keep = np.nonzero(ok)[0]
    _, u = np.unique(np.sort(fw[keep], axis=1), axis=0, return_index=True)
    keep = keep[np.sort(u)]
    f2 = fw[keep]
    used, inv2 = np.unique(f2, return_inverse=True)
    return v[first][used], inv2.reshape(-1, 3), keep


def welded_ids(v, rel=1e-6):
    """Vertex -> welded vertex id (positions equal within diag*rel)."""
    v = np.asarray(v, np.float64)
    diag = np.linalg.norm(v.max(0) - v.min(0)) + 1e-30
    q = np.round(v / (diag * rel)).astype(np.int64)
    return np.unique(q, axis=0, return_inverse=True)[1].reshape(-1)


def face_pairs(v, f):
    """Pairs of faces (in GLB order) that share an edge (welded positions); degenerate faces have none. -> (E,2) int32"""
    fw = welded_ids(v)[f]
    nF = len(f)
    ok = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])
    fid = np.nonzero(ok)[0]
    fw = fw[fid]
    e = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
    ef = np.tile(fid, 3)
    nv = int(fw.max()) + 1 if len(fw) else 1
    key = np.minimum(e[:, 0], e[:, 1]) * nv + np.maximum(e[:, 0], e[:, 1])
    o = np.argsort(key, kind="stable")
    ks, fs = key[o], ef[o]
    same = (ks[1:] == ks[:-1]) & (fs[1:] != fs[:-1])
    return np.stack([fs[:-1][same], fs[1:][same]], 1).astype(np.int32)


# ---------------------------------------------------------------------------------------------------- preview
def _pad(b):
    return b + b"\0" * (-len(b) % 4)


def preview_glb(g, face_label, colors, tint=0.65):
    """Original geometry (world space), one colour per part. Primitives whose material has a base colour texture keep it: COLOR_0 only
    tints (glTF multiplies the two), other primitives get the plain part colour. Vertices are split per (vertex, part) for sharp borders.
    face_label (F,) int in GLB face order, colors (L,3) float."""
    js = g["js"]
    L = len(colors)
    chunks, views, accs, prims_out = [], [], [], []

    def add(arr, target=None, extra=None):
        raw = np.ascontiguousarray(arr).tobytes()
        off = sum(len(c) for c in chunks)
        chunks.append(_pad(raw))
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target:
            bv["target"] = target
        views.append(bv)
        comps = {1: "SCALAR", 2: "VEC2", 3: "VEC3"}[arr.shape[1] if arr.ndim == 2 else 1]
        ct = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125}[arr.dtype]
        a = {"bufferView": len(views) - 1, "componentType": ct, "count": len(arr), "type": comps}
        a.update(extra or {})
        accs.append(a)
        return len(accs) - 1

    materials = [json.loads(json.dumps(m)) for m in js.get("materials", [])]
    plain = len(materials)
    materials.append({"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.8}, "doubleSided": True})
    for m in materials:
        m["doubleSided"] = True
    for p in g["prims"]:
        nt = len(p["tri"])
        if nt == 0:
            continue
        lab = face_label[p["first_tri"]:p["first_tri"] + nt]
        key = p["tri"].reshape(-1) * (L + 1) + np.repeat(lab, 3)
        uk, inv = np.unique(key, return_inverse=True)
        vi, vl = uk // (L + 1), uk % (L + 1)
        pos = p["pos"][vi].astype(np.float32)
        tri = inv.reshape(-1, 3)
        t = pos[tri]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nrm = np.zeros_like(pos)
        for k in range(3):
            np.add.at(nrm, tri[:, k], fn)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        m = p["material"]
        textured = (p["uv"] is not None and m is not None and "baseColorTexture" in js["materials"][m].get("pbrMetallicRoughness", {}))
        col = colors[vl]
        if textured:
            col = (1 - tint) + tint * col
        attrs = {"POSITION": add(pos, 34962, {"min": pos.min(0).tolist(), "max": pos.max(0).tolist()}), "NORMAL": add(nrm.astype(np.float32), 34962),
                 "COLOR_0": add(col.astype(np.float32), 34962)}
        if textured:
            attrs["TEXCOORD_0"] = add(p["uv"][vi].astype(np.float32), 34962)
        prims_out.append({"attributes": attrs, "indices": add(tri.reshape(-1).astype(np.uint32)[:, None], 34963), "material": m if textured else plain})
    images = []
    for im in js.get("images", []):
        im = dict(im)
        if "bufferView" in im:
            bv = js["bufferViews"][im["bufferView"]]
            raw = g["bin"][bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
            off = sum(len(c) for c in chunks)
            chunks.append(_pad(raw))
            views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
            im["bufferView"] = len(views) - 1
        images.append(im)
    binb = b"".join(chunks)
    out = {"asset": {"version": "2.0", "generator": "p3sam-interactive"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "preview"}],
           "meshes": [{"name": "preview", "primitives": prims_out}], "materials": materials, "buffers": [{"byteLength": len(binb)}], "bufferViews": views, "accessors": accs}
    for k in ("textures", "samplers"):
        if k in js:
            out[k] = js[k]
    if images:
        out["images"] = images
    ext = [e for e in js.get("extensionsUsed", []) if e not in ("KHR_draco_mesh_compression", "KHR_mesh_quantization", "EXT_meshopt_compression", "KHR_texture_basisu")]
    if ext:
        out["extensionsUsed"] = ext
    jb = _pad(json.dumps(out, separators=(",", ":")).encode())
    jb = jb.replace(b"\0", b" ")
    total = 12 + 8 + len(jb) + 8 + len(binb)
    return struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(binb), 0x004E4942) + binb
