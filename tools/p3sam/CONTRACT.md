# Interactive part picker (P3-SAM) - contract between the app UI and `p3sam_interactive.py`

Pack: release `p3sam-v1`, `p3sam_info.json` **version >= 2** (version 1 packs only have Auto Split; `p3sam_split.py` is unchanged and keeps working with v2).
Script: `app/src/main/assets/blender/p3sam_interactive.py` (needs the pack mounted at `/opt/p3sam`; `--models` is that directory).
Always: `blender -b --factory-startup --python p3sam_interactive.py -- <command> ...`. Exit code 0 = success; on failure a Python traceback is on stderr.
Progress: lines `[step i/N] text` on stdout (encode and split: N = 4). Everything else printed is log noise.
Python only (no `bpy` import): the pack's numpy GLB reader decides the face order, not Blender's importer.

## Face indices (the one thing both sides must agree on)
Face `i` = the i-th triangle when the GLB is read **exactly like `viewer/GltfMesh.kt`**:
nodes depth first from `scenes[scene].nodes` (no scene: every node in order), children in order; for each node with a `mesh`, its primitives in order;
only primitives with `mode` 4 (or none) and a `POSITION`; triangles in index order (no `indices`: 0,1,2, 3,4,5, ...); a trailing partial triangle is ignored;
all primitives concatenated. Node world transforms are applied except for nodes that have a `skin` (identity). So `faces` in masks.json / labels.json index
`GltfMesh.indices[3*i .. 3*i+2]` directly. Coordinates everywhere = the viewer's scene space (glTF Y-up, node transforms applied).

## 1. encode (once per model, the slow step)
`-- encode --mesh in.glb --cache DIR --models M --threads N`
Writes into DIR (created): `feat.npy` (P x 512 float16), `points.npy` (P x 3 float32, GLB coordinates), `face_map.npy` (F int32: nearest sample point of each
triangle's centroid), `meta.json` `{"faces":F,"points":P,"version":1,...extra keys, ignore them}`, plus `adj.npy` (face adjacency, used by `prompt`). P = 16384.
Keep DIR as long as the mesh is unchanged (~17 MB for 40k faces; it does not grow much with F: feat is 16 MB, the rest is a few bytes per face).
Delete it when the mesh changes.

## 2. prompt (one per tap, fast, does not load the encoder)
`-- prompt --cache DIR --models M --point x,y,z [--face f] [--threads N]`
`--point` = the tapped surface point (viewer coordinates). A negative first coordinate is fine (`--point -0.1,0.2,0.3` is accepted). `--face` = the tapped triangle
index (optional, makes sure that triangle is in every candidate). Writes `DIR/masks.json`:
`{"candidates":[{"faces":[int,...],"score":0.93}, ...]}` - 1 to 3 candidates ordered small -> large (e.g. finger/hand, arm, whole arm+torso);
`faces` sorted, each candidate is one connected region containing the tapped spot; `score` = the model's predicted IoU (0..1, only for ranking/UI hints).
Candidates are never identical; if the model finds only one distinct region you get one.
Taps are independent of each other; the UI keeps its own list of chosen parts.

## 3. split (final step)
`-- split --mesh in.glb --labels labels.json --pegs 0|1 --peg-size 0.4 --out OUTDIR [--threads N]`
`labels.json` = `{"parts":[{"name":"Head","faces":[...]}, ...]}`. Faces in no part go to a part named `Rest` (merged into your own part called `Rest`
if you have one). A face listed in two parts goes to the part listed **last**. Parts with no faces are skipped. `--peg-size` has the same meaning as
Auto Split: peg radius relative to the joint (0.2..0.6); it is ignored with `--pegs 0`.
Writes `OUTDIR/<name>.glb` per part (name made file-safe: letters, digits, `._-`, others become `_`, duplicates get `_2`), `OUTDIR/parts.zip` (those GLBs),
`OUTDIR/preview.glb` (the whole model in the same space, one colour per part; primitives with a base colour texture keep the texture, tinted by the part colour,
others get the plain part colour) and `OUTDIR/split.json` (`parts:[{name,file,faces_in,triangles,manifold,closed}]`, `pegs_ok`, `pegs_total`, `seconds`).
Each part is a closed manifold solid (open cuts are capped); part GLBs are plain grey geometry in the model's space (no textures).

## Pack version 2 notes
`p3sam_py.zip` additionally holds `p3s_glb.py` and `p3s_interactive.py` (the script above is a thin wrapper that unzips and calls it).
Re-download only `p3sam_py.zip` + `p3sam_info.json` when moving from pack v1 to v2 (the ONNX files are identical).
