"""Interactive "tap to select a part" on top of P3-SAM: encode once, prompt per tap, split from the user's part lists.

  encode  --mesh in.glb --cache DIR [--models M] [--threads N]      encoder once -> DIR/{feat.npy, points.npy, face_map.npy, adj.npy, meta.json}
  prompt  --cache DIR --point x,y,z [--face f] [--models M]          heads only (no encoder) -> DIR/masks.json
  split   --mesh in.glb --labels labels.json --out OUT [--pegs 1]    closed manifold parts + parts.zip + preview.glb

Contract (face indices, files): tools/p3sam/CONTRACT.md. Called by app/src/main/assets/blender/p3sam_interactive.py.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3s_glb as GL  # noqa: E402
import p3s_np as N  # noqa: E402
import p3s_post as PP  # noqa: E402
import p3s_split as SP  # noqa: E402

VERSION = 1
DENSE = 100000
BUDGET = 24000
HEADS = 16384


def step(i, n, msg):
    print(f"[step {i}/{n}] {msg}", flush=True)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    os.replace(tmp, path)


def save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------- encode
def encode(a):
    t0 = time.time()
    N.tame_malloc()
    os.makedirs(a.cache, exist_ok=True)
    step(1, 4, "Reading the model")
    g = GL.read_glb(a.mesh)
    v, f = g["v"], g["f"]
    print(f"P3I mesh {len(v)} vertices, {len(f)} triangles", flush=True)
    step(2, 4, "Sampling the surface")
    pts, nrm, _ = N.sample_surface(v, f, DENSE, 1)
    pn = N.normalize_pc(pts).astype(np.float32)
    c = (pts.max(0) + pts.min(0)) / 2
    s = float(np.abs((pts.max(0) - pts.min(0)) / 2).max()) + 1e-10
    sub = np.unique(np.linspace(0, len(pn) - 1, HEADS).astype(np.int64))
    step(3, 4, "Understanding the shape (encoder, the slow part)")
    model = N.P3Sam(os.path.join(a.models, "p3sam_enc.onnx"), os.path.join(a.models, "p3sam_heads.onnx"), a.threads, log=lambda m: print(m, flush=True))
    feats = model.features(pn, nrm.astype(np.float32), sub, budget=BUDGET)
    t_enc = time.time() - t0
    step(4, 4, "Saving")
    P = pts[sub].astype(np.float32)
    cent = v[f].mean(1)
    _, fmap = cKDTree(P).query(cent)
    save_npy(os.path.join(a.cache, "feat.npy"), feats.astype(np.float16))
    save_npy(os.path.join(a.cache, "points.npy"), P)
    save_npy(os.path.join(a.cache, "face_map.npy"), fmap.astype(np.int32))
    save_npy(os.path.join(a.cache, "adj.npy"), GL.face_pairs(v, f))
    write_json(os.path.join(a.cache, "meta.json"), {"faces": int(len(f)), "points": int(len(P)), "version": VERSION,
                                                   "norm_center": c.tolist(), "norm_scale": s, "grid": round(float(model.grid_size), 5),
                                                   "seconds": {"encoder": round(t_enc, 1), "total": round(time.time() - t0, 1)}, "peak_rss_mb": round(N.hwm_mb())})
    print(f"P3I encode done {time.time() - t0:.1f}s peak rss {N.hwm_mb():.0f} MB", flush=True)


# ---------------------------------------------------------------------------------------------------- prompt
def clean_mask(A, m, seeds, deg):
    """Face mask -> one clean region: one round of majority smoothing (holes in, spurs out), then the connected piece(s) holding the seed faces."""
    for _ in range(2):
        nb = A @ m.astype(np.float32)
        add = (~m) & (nb >= 2) & (nb > deg / 2)
        drop = m & (deg - nb >= 2) & (nb < deg / 2)
        m = (m | add) & ~drop
    idx = np.nonzero(m)[0]
    if len(idx) == 0:
        return m
    sub = A[idx][:, idx]
    nc, cc = sp.csgraph.connected_components(sub, directed=False)
    pos = np.full(len(m), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    sd = seeds[m[seeds]] if len(seeds) else seeds
    if len(sd):
        keep = np.unique(cc[pos[sd]])
    else:
        keep = [np.bincount(cc).argmax()]
    out = np.zeros(len(m), bool)
    out[idx[np.isin(cc, keep)]] = True
    return out


def prompt(a):
    t0 = time.time()
    N.tame_malloc()
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    P = np.load(os.path.join(a.cache, "points.npy"))
    feats = np.load(os.path.join(a.cache, "feat.npy")).astype(np.float32)
    fmap = np.load(os.path.join(a.cache, "face_map.npy"))
    adj = np.load(os.path.join(a.cache, "adj.npy"))
    nF = int(meta["faces"])
    x = np.array([float(t) for t in a.point.split(",")], np.float64)
    if x.shape != (3,):
        raise SystemExit("--point must be x,y,z")
    _, pi = cKDTree(P).query(x)  # the heads were trained on surface points: snap to the nearest sample
    pn = ((P.astype(np.float64) - np.array(meta["norm_center"])) / meta["norm_scale"]).astype(np.float32)
    t = time.time()
    s = N.session(os.path.join(a.models, "p3sam_heads.onnx"), a.threads)
    logits, iou = s.run(None, {"feats": feats, "points": pn, "prompts": pn[pi][None]})
    t_heads = time.time() - t
    del s
    A = sp.coo_matrix((np.ones(2 * len(adj), np.float32), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(nF, nF)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    seeds = np.nonzero(fmap == pi)[0]
    if a.face is not None and 0 <= a.face < nF:
        seeds = np.unique(np.r_[seeds, a.face])
    cands = []
    for j in range(3):
        pm = logits[:, 0, j] > 0
        if not pm[pi]:
            pm[pi] = True
        m = clean_mask(A, pm[fmap], seeds, deg)
        if m.any():
            cands.append((m, float(iou[0, j])))
    if not cands:
        m = np.zeros(nF, bool)
        m[seeds] = True
        cands.append((m, 0.0))
    cands.sort(key=lambda c: int(c[0].sum()))
    out = []
    for m, sc in cands:  # drop near-duplicates (keep the better scored)
        dup = [k for k, (m2, _) in enumerate(out) if (m & m2).sum() / max((m | m2).sum(), 1) > 0.9]
        if dup:
            k = dup[0]
            if sc > out[k][1]:
                out[k] = (m, sc)
            continue
        out.append((m, sc))
    out.sort(key=lambda c: int(c[0].sum()))
    write_json(os.path.join(a.cache, "masks.json"),
               {"candidates": [{"faces": np.nonzero(m)[0].tolist(), "score": round(sc, 4)} for m, sc in out]})
    print(f"P3I prompt done {time.time() - t0:.2f}s (heads {t_heads:.2f}s) candidates {[int(m.sum()) for m, _ in out]} peak rss {N.hwm_mb():.0f} MB", flush=True)


# ---------------------------------------------------------------------------------------------------- split
def safe_name(n, used):
    b = re.sub(r"[^A-Za-z0-9._-]+", "_", n.strip()).strip("._") or "part"
    k, s = b, 2
    while k.lower() in used:
        k, s = f"{b}_{s}", s + 1
    used.add(k.lower())
    return k


def split(a):
    t0 = time.time()
    N.tame_malloc()
    os.makedirs(a.out, exist_ok=True)
    step(1, 4, "Reading the model")
    g = GL.read_glb(a.mesh)
    nF = len(g["f"])
    spec = json.load(open(a.labels))["parts"]
    names = [p["name"] for p in spec]
    lab = np.full(nF, -1, np.int64)
    for k, p in enumerate(spec):  # a face listed twice goes to the part listed last
        fi = np.asarray(p["faces"], np.int64)
        fi = fi[(fi >= 0) & (fi < nF)]
        lab[fi] = k
    rest = [k for k, n in enumerate(names) if n.strip().lower() == "rest"]
    if (lab < 0).any():
        if rest:
            lab[lab < 0] = rest[0]
        else:
            names.append("Rest")
            lab[lab < 0] = len(names) - 1
    step(2, 4, "Cutting into closed parts")
    v2, f2, keep = GL.weld(g["v"], g["f"])
    G = PP.FaceGraph(v2, f2)
    res = SP.split_parts(G, lab[keep], pegs=bool(a.pegs), peg_size=a.peg_size, log=lambda m: print(m, flush=True))
    step(3, 4, "Writing parts")
    used, files, info = set(), [], []
    for l, p in sorted(res["parts"].items()):
        nm = safe_name(names[l], used)
        data = SP.glb_bytes(p["v"], p["f"], None, nm)
        open(os.path.join(a.out, nm + ".glb"), "wb").write(data)
        files.append((nm + ".glb", data))
        e = np.sort(np.concatenate([p["f"][:, [0, 1]], p["f"][:, [1, 2]], p["f"][:, [2, 0]]]), 1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        info.append(dict(name=names[l], file=nm + ".glb", faces_in=int((lab == l).sum()), triangles=int(len(p["f"])), manifold=bool(p["ok"]), closed=bool((cnt == 2).all())))
    SP.write_zip(os.path.join(a.out, "parts.zip"), files)
    step(4, 4, "Writing the preview")
    labs = sorted(set(int(x) for x in np.unique(lab)))
    pal = SP.palette(len(names))
    for k, n in enumerate(names):
        if n.strip().lower() == "rest":
            pal[k] = (0.72, 0.72, 0.72)
    open(os.path.join(a.out, "preview.glb"), "wb").write(GL.preview_glb(g, lab, pal))
    stats = dict(parts=info, pegs_ok=int(sum(1 for q in res["pegs"] if q.get("ok"))), pegs_total=int(len(res["pegs"])), seconds=round(time.time() - t0, 1), peak_rss_mb=round(N.hwm_mb()))
    write_json(os.path.join(a.out, "split.json"), stats)
    print("P3I split done " + json.dumps(stats), flush=True)


def main(argv):
    ap = argparse.ArgumentParser(prog="p3sam_interactive")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--models", default="/opt/p3sam")
        p.add_argument("--threads", type=int, default=0)
    e = sub.add_parser("encode")
    e.add_argument("--mesh", required=True)
    e.add_argument("--cache", required=True)
    common(e)
    q = sub.add_parser("prompt")
    q.add_argument("--cache", required=True)
    q.add_argument("--point", required=True)
    q.add_argument("--face", type=int, default=None)
    common(q)
    s = sub.add_parser("split")
    s.add_argument("--mesh", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--pegs", type=int, default=1)
    s.add_argument("--peg-size", type=float, default=0.4)
    common(s)
    argv = list(argv)
    for i, t in enumerate(argv[:-1]):  # "--point -0.1,0.2,0.3" would be read as a flag: glue the value on
        if t == "--point":
            argv[i:i + 2] = ["--point=" + argv[i + 1]]
            break
    a = ap.parse_args(argv)
    if a.threads <= 0:
        a.threads = min(4, os.cpu_count() or 4)
    {"encode": encode, "prompt": prompt, "split": split}[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
