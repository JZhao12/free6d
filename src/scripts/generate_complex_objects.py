"""
Procedural Complex & Industrial CAD Object Suite Generator (exact mm units).

Generates watertight `.ply` (for Free6D / pyrender) and 3D-printable `.stl` meshes in
`assets/complex_objects/` directly matching the professor's meeting notes:
1. obj_000001 (`trapezoidal_pipe`): Oblique-cut trapezoidal industrial pipe with alignment tab.
2. obj_000002 (`flange_3dprint`): Symmetric textureless 3D-printed 6-bolt industrial flange.
3. obj_000003 (`l_bracket_3dprint`): Thin-walled gusseted 3D-printed L-bracket (+ tolerance-warped variant).
4. obj_000004 (`specular_coupling`): Thin-walled metallic stainless stepped pipe coupling.
5. obj_000005 (`small_precision_block`): 24 mm precision part (<29 mm, proving explicit-unit handling).

Usage:
    python -m src.scripts.generate_complex_objects [--out_dir assets/complex_objects]
"""
import argparse
import json
import math
import os
import os.path as osp
from typing import Dict, List

import numpy as np
import trimesh

from src.next.symmetry import discover_cad_symmetries


def _paint(mesh: trimesh.Trimesh, rgba_u8: List[int]) -> trimesh.Trimesh:
    c = np.tile(np.asarray(rgba_u8, dtype=np.uint8), (len(mesh.vertices), 1))
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=c)
    return mesh


def make_trapezoidal_pipe() -> trimesh.Trimesh:
    """
    Trapezoidal oblique-cut industrial water pipe (mm):
    - Outer trapezoidal cross-section tapering from 48x38 mm to 36x28 mm along Z (length 108 mm)
    - Oblique 32-deg beveled top cut (breaks 180-deg symmetry!)
    - Side collar flange + asymmetric alignment boss on +X
    """
    n_rings = 24
    # Build outer wall of a lofted trapezoidal prism with oblique top cut
    # 2D trapezoid vertices (CCW) at z=0 and z=1
    base_poly = np.array([[-24.0, -18.0], [24.0, -18.0], [17.0, 20.0], [-17.0, 20.0]], dtype=np.float64)
    top_poly = np.array([[-18.0, -13.0], [18.0, -13.0], [13.0, 15.0], [-13.0, 15.0]], dtype=np.float64)

    # Subdivide perimeter for smooth facets
    def _subdiv(poly, per_edge=6):
        pts = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            for s in range(per_edge):
                pts.append(a + (b - a) * (s / per_edge))
        return np.array(pts, dtype=np.float64)

    p0 = _subdiv(base_poly, 6)
    p1 = _subdiv(top_poly, 6)
    m = len(p0)

    verts = []
    faces = []
    length = 108.0
    for r in range(n_rings):
        t = r / float(n_rings - 1)
        xy = (1.0 - t) * p0 + t * p1
        # Oblique bevel cut at top end: z varies with x on the upper half
        z_top_offset = 0.52 * xy[:, 0] * (t ** 2)
        z = -0.5 * length + t * length + z_top_offset
        verts.append(np.column_stack([xy, z]))

    verts_arr = np.vstack(verts)
    for r in range(n_rings - 1):
        for j in range(m):
            jn = (j + 1) % m
            a = r * m + j
            b = r * m + jn
            c = (r + 1) * m + jn
            d = (r + 1) * m + j
            faces.append([a, b, c])
            faces.append([a, c, d])

    # Cap bottom and top with center vertices (watertight)
    c_bot = len(verts_arr)
    bot_center = np.array([[0.0, 0.0, -0.5 * length]])
    c_top = c_bot + 1
    top_center = np.array([[0.0, 0.0, 0.5 * length]])
    verts_arr = np.vstack([verts_arr, bot_center, top_center])
    for j in range(m):
        jn = (j + 1) % m
        faces.append([c_bot, jn, j])
        top_row = (n_rings - 1) * m
        faces.append([c_top, top_row + j, top_row + jn])

    body = trimesh.Trimesh(vertices=verts_arr, faces=np.array(faces, dtype=np.int64), process=True)
    # Add bottom mounting collar & asymmetric side port boss
    collar = trimesh.creation.box(extents=[56.0, 44.0, 12.0])
    collar.apply_translation([0.0, 0.0, -0.5 * length + 6.0])
    boss = trimesh.creation.cylinder(radius=10.5, height=24.0, sections=24)
    boss.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    boss.apply_translation([22.0, 2.0, 12.0])

    mesh = trimesh.util.concatenate([body, collar, boss])
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return _paint(mesh, [78, 126, 178, 255])


def make_flange_3dprint() -> trimesh.Trimesh:
    """
    Symmetric textureless 3D-printed industrial flange (84 mm OD, 42 mm tall):
    Base disc + central hub + 6 symmetric bolt bosses (C6 rotational symmetry).
    """
    base = trimesh.creation.cylinder(radius=42.0, height=11.0, sections=48)
    base.apply_translation([0.0, 0.0, -15.5])
    hub = trimesh.creation.cylinder(radius=21.0, height=31.0, sections=48)
    hub.apply_translation([0.0, 0.0, 5.5])
    lip = trimesh.creation.annulus(r_min=13.0, r_max=24.0, height=6.0, sections=48)
    lip.apply_translation([0.0, 0.0, 18.0])
    parts = [base, hub, lip]
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        boss = trimesh.creation.cylinder(radius=5.2, height=15.0, sections=20)
        boss.apply_translation([32.0 * math.cos(ang), 32.0 * math.sin(ang), -12.0])
        parts.append(boss)
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_translation(-mesh.bounding_box.centroid)
    # Matte light-grey PLA 3D print
    return _paint(mesh, [185, 188, 192, 255])


def make_l_bracket_3dprint(warp_mm: float = 0.0) -> trimesh.Trimesh:
    """
    Thin-walled gusseted 3D-printed L-bracket (95 x 65 x 55 mm).
    If `warp_mm > 0`, applies smooth FDM thermal warping + scale tolerance (for Direction D testing).
    """
    base_plate = trimesh.creation.box(extents=[95.0, 65.0, 9.0])
    base_plate.apply_translation([0.0, 0.0, -23.0])
    vert_plate = trimesh.creation.box(extents=[10.0, 65.0, 55.0])
    vert_plate.apply_translation([-42.5, 0.0, 0.0])
    # Triangular gusset ribs
    rib_verts = np.array(
        [
            [-37.5, -4.0, -18.5],
            [28.0, -4.0, -18.5],
            [-37.5, -4.0, 24.0],
            [-37.5, 4.0, -18.5],
            [28.0, 4.0, -18.5],
            [-37.5, 4.0, 24.0],
        ]
    )
    rib_faces = np.array(
        [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    )
    rib_l = trimesh.Trimesh(vertices=rib_verts.copy(), faces=rib_faces)
    rib_l.apply_translation([0.0, -22.0, 0.0])
    rib_r = trimesh.Trimesh(vertices=rib_verts.copy(), faces=rib_faces)
    rib_r.apply_translation([0.0, 22.0, 0.0])
    # Alignment peg on base plate
    peg = trimesh.creation.cylinder(radius=7.0, height=14.0, sections=24)
    peg.apply_translation([28.0, 16.0, -14.0])

    mesh = trimesh.util.concatenate([base_plate, vert_plate, rib_l, rib_r, peg])
    mesh.apply_translation(-mesh.bounding_box.centroid)
    if warp_mm > 0.0:
        v = np.asarray(mesh.vertices, dtype=np.float64).copy()
        # Simulate +2% X shrinkage & mild Z corner curling typical of FDM prints
        v[:, 0] *= 1.0 + (warp_mm / 95.0)
        v[:, 2] += warp_mm * 0.5 * ((v[:, 0] / 47.5) ** 2)
        mesh = trimesh.Trimesh(vertices=v, faces=mesh.faces.copy(), process=True)
        mesh.apply_translation(-mesh.bounding_box.centroid)
    return _paint(mesh, [215, 212, 205, 255])


def make_specular_coupling() -> trimesh.Trimesh:
    """
    Thin-walled stepped stainless-steel industrial coupling (62 mm OD, 34 mm tall).
    Challenges: continuous rotational symmetry, thin rim, and bright specular glare.
    """
    outer_ring = trimesh.creation.annulus(r_min=24.0, r_max=31.0, height=16.0, sections=64)
    outer_ring.apply_translation([0.0, 0.0, -9.0])
    step_ring = trimesh.creation.annulus(r_min=20.0, r_max=26.5, height=18.0, sections=64)
    step_ring.apply_translation([0.0, 0.0, 8.0])
    # 4 external wrench grip lugs
    parts = [outer_ring, step_ring]
    for k in range(4):
        ang = 2.0 * math.pi * k / 4.0
        lug = trimesh.creation.box(extents=[7.0, 9.0, 12.0])
        T = trimesh.transformations.rotation_matrix(ang, [0, 0, 1])
        T[:3, 3] = [31.5 * math.cos(ang), 31.5 * math.sin(ang), -9.0]
        lug.apply_transform(T)
        parts.append(lug)
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return _paint(mesh, [202, 208, 215, 255])


def make_small_precision_block() -> trimesh.Trimesh:
    """
    Small 16 x 12 x 10 mm precision industrial key block (diameter ~23 mm < 29 mm trap for legacy --unit auto).
    """
    block = trimesh.creation.box(extents=[16.0, 12.0, 9.0])
    step = trimesh.creation.box(extents=[7.0, 12.0, 4.5])
    step.apply_translation([-4.5, 0.0, 6.75])
    pin = trimesh.creation.cylinder(radius=2.2, height=5.0, sections=20)
    pin.apply_translation([4.5, 0.0, 6.5])
    mesh = trimesh.util.concatenate([block, step, pin])
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return _paint(mesh, [160, 118, 72, 255])


def generate_all(out_dir: str = "assets/complex_objects") -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    builders = [
        (1, "trapezoidal_pipe", make_trapezoidal_pipe(), False),
        (2, "flange_3dprint", make_flange_3dprint(), False),
        (3, "l_bracket_3dprint", make_l_bracket_3dprint(warp_mm=0.0), False),
        (4, "specular_coupling", make_specular_coupling(), True),
        (5, "small_precision_block", make_small_precision_block(), False),
    ]

    manifest = {"unit": "mm", "objects": []}
    models_info = {}
    for oid, name, mesh, metallic in builders:
        ply_path = osp.join(out_dir, f"obj_{oid:06d}.ply")
        stl_path = osp.join(out_dir, f"{name}.stl")
        mesh.export(ply_path)
        mesh.export(stl_path)

        bounds = mesh.bounds
        extents = mesh.extents
        diameter = float(np.linalg.norm(extents))
        sym_info = discover_cad_symmetries(np.asarray(mesh.vertices), tol_ratio=0.025)

        entry = {
            "obj_id": oid,
            "name": name,
            "ply_path": ply_path,
            "stl_path": stl_path,
            "unit": "mm",
            "metallic": metallic,
            "diameter_mm": round(diameter, 2),
            "extents_mm": [round(float(x), 2) for x in extents],
            "n_vertices": int(len(mesh.vertices)),
            "n_faces": int(len(mesh.faces)),
            "is_symmetric": bool(sym_info["is_symmetric"]),
            "is_continuous_sym": bool(sym_info["is_continuous"]),
            "n_sym_transforms": int(len(sym_info["transforms"])),
        }
        manifest["objects"].append(entry)
        models_info[str(oid)] = {
            "diameter": diameter,
            "min_x": float(bounds[0, 0]),
            "min_y": float(bounds[0, 1]),
            "min_z": float(bounds[0, 2]),
            "size_x": float(extents[0]),
            "size_y": float(extents[1]),
            "size_z": float(extents[2]),
            "symmetries_discrete": [T.reshape(-1).tolist() for T in sym_info["transforms"][1:]],
        }

    # Also export tolerance-warped L-bracket (+2.5 mm FDM distortion) for Direction D robustness test
    warped = make_l_bracket_3dprint(warp_mm=2.5)
    warped_ply = osp.join(out_dir, "obj_000003_tolerant.ply")
    warped_stl = osp.join(out_dir, "l_bracket_3dprint_tolerant.stl")
    warped.export(warped_ply)
    warped.export(warped_stl)
    manifest["tolerant_variant"] = {
        "base_obj_id": 3,
        "warp_mm": 2.5,
        "ply_path": warped_ply,
        "stl_path": warped_stl,
    }

    with open(osp.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(osp.join(out_dir, "models_info.json"), "w") as f:
        json.dump(models_info, f, indent=2)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", default="assets/complex_objects")
    args = p.parse_args()
    manifest = generate_all(args.out_dir)
    for o in manifest["objects"]:
        print(
            f"[CAD] obj_{o['obj_id']:06d} {o['name']:22s} | dia={o['diameter_mm']:6.1f}mm "
            f"| ext={o['extents_mm']} | sym={o['is_symmetric']} (n={o['n_sym_transforms']}) | metallic={o['metallic']}"
        )
    print(f"Saved {len(manifest['objects'])} CADs + tolerant variant to {args.out_dir}")


if __name__ == "__main__":
    main()
