"""CI picture for the interactive part picker: one row per prompt (3 candidates small -> large, faces of the candidate in colour, the
chosen one in red, the tapped point as a dot) + a second picture of the split (one colour per part).

  python interactive_preview.py --mesh in.glb --runs DIR (prompt_<name>.json = {point, chosen, masks: masks.json content}) --labels labels.json --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone"))
import p3s_glb as GL  # noqa: E402


def draw(ax, v, f, fc, pt=None, title=""):
    from matplotlib.collections import PolyCollection
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.5 + 0.5 * np.abs(n[:, 2])
    o = np.argsort(tri[:, :, 2].mean(1))
    ax.add_collection(PolyCollection(tri[o][:, :, :2], facecolors=np.clip(fc[o] * shade[o, None], 0, 1), edgecolors="none"))
    ax.set_xlim(v[:, 0].min(), v[:, 0].max())
    ax.set_ylim(v[:, 1].min(), v[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    if pt is not None:
        ax.plot([pt[0]], [pt[1]], "o", ms=6, mfc="yellow", mec="black")
    ax.set_title(title, fontsize=8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = GL.read_glb(a.mesh)
    v, f = g["v"], g["f"]
    runs = [json.load(open(os.path.join(a.runs, n))) | {"name": n[7:-5]} for n in sorted(os.listdir(a.runs)) if n.startswith("prompt_") and n.endswith(".json")]
    fig, axs = plt.subplots(len(runs), 3, figsize=(9, 3.2 * len(runs)), dpi=90, squeeze=False)
    for r, run in enumerate(runs):
        cands = run["masks"]["candidates"]
        for c in range(3):
            ax = axs[r][c]
            if c >= len(cands):
                ax.axis("off")
                continue
            fc = np.tile([0.78, 0.78, 0.78], (len(f), 1))
            fc[np.asarray(cands[c]["faces"], np.int64)] = [0.9, 0.15, 0.1] if c == run["chosen"] else [0.2, 0.45, 0.9]
            draw(ax, v, f, fc, run["point"], f"{run['name']} cand {c}{' CHOSEN' if c == run['chosen'] else ''}: {len(cands[c]['faces'])} faces, score {cands[c]['score']}")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "masks.png"))
    plt.close(fig)
    if a.labels:
        spec = json.load(open(a.labels))["parts"]
        lab = np.full(len(f), len(spec), np.int64)
        for k, p in enumerate(spec):
            lab[np.asarray(p["faces"], np.int64)] = k
        import colorsys
        pal = np.array([colorsys.hsv_to_rgb((i * 0.381966) % 1.0, 0.65, 0.95) for i in range(len(spec) + 1)])
        pal[len(spec)] = 0.75
        fig, axs = plt.subplots(1, 2, figsize=(8, 4.5), dpi=90)
        draw(axs[0], v, f, pal[lab], None, "split: " + ", ".join(p["name"] for p in spec) + ", Rest")
        c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
        v2 = np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1)  # side view
        draw(axs[1], v2, f, pal[lab], None, "side")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "split.png"))


if __name__ == "__main__":
    main()
