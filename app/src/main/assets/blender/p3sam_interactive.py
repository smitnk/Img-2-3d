"""Tap-to-select parts (P3-SAM, interactive) inside headless Blender 4.2 (only its Python: numpy, scipy, onnxruntime, manifold3d; no torch, no bpy import).

  blender -b --factory-startup --python p3sam_interactive.py -- encode --mesh in.glb --cache DIR --models /opt/p3sam --threads 4
  blender ... -- prompt --cache DIR --models /opt/p3sam --point x,y,z [--face f]
  blender ... -- split  --mesh in.glb --labels labels.json --pegs 1 --peg-size 0.4 --out OUTDIR

The GLB is read by the pack's own numpy reader (p3s_glb.py) so face indices equal the viewer's triangle order. Contract: tools/p3sam/CONTRACT.md.
Needs pack p3sam-v1 with p3sam_info.json version >= 2 (p3sam_py.zip holds p3s_interactive.py + p3s_glb.py).
"""
import os
import shutil
import sys
import zipfile


def unpack(pack):
    root, zp = os.path.join(pack, "p3sam_py"), os.path.join(pack, "p3sam_py.zip")
    stamp = os.path.join(root, ".stamp")
    want = f"{os.path.getsize(zp)}-{int(os.path.getmtime(zp))}"
    if not (os.path.isfile(os.path.join(root, "p3s_interactive.py")) and os.path.isfile(stamp) and open(stamp).read() == want):
        shutil.rmtree(root, ignore_errors=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(root)
        open(stamp, "w").write(want)
    return root


argv = sys.argv[sys.argv.index("--") + 1:]
pack = argv[argv.index("--models") + 1] if "--models" in argv else "/opt/p3sam"
root = unpack(pack)
sys.path.insert(0, os.path.join(root, "pylibs"))
sys.path.insert(0, root)
import p3s_interactive  # noqa: E402

p3s_interactive.main(argv)
