import numpy as np
import trimesh


def load_mesh(path, ORIGIN_GEOMETRY="BOUNDS"):
    mesh = as_mesh(trimesh.load(path))
    if ORIGIN_GEOMETRY == "BOUNDS":
        AABB = mesh.bounds
        center = np.mean(AABB, axis=0)
        mesh.vertices -= center
    return mesh


def get_bbox_from_mesh(mesh):
    AABB = mesh.bounds
    OBB = AABB_to_OBB(AABB)
    return OBB


def get_obj_diameter(mesh_path):
    mesh = load_mesh(mesh_path)
    extents = mesh.extents * 2
    return np.linalg.norm(extents)


def as_mesh(scene_or_mesh):
    """Convert a trimesh.Scene into a single trimesh.Trimesh while preserving transforms and visuals."""
    if isinstance(scene_or_mesh, trimesh.Scene):
        if len(scene_or_mesh.geometry) == 0:
            raise ValueError("Cannot convert an empty trimesh.Scene to a mesh")
        geometries = [
            g for g in scene_or_mesh.dump()
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0
        ]
        if not geometries:
            raise ValueError("trimesh.Scene contains no non-empty Trimesh geometry")
        result = geometries[0] if len(geometries) == 1 else trimesh.util.concatenate(geometries)
    else:
        result = scene_or_mesh
    return result


def AABB_to_OBB(AABB):
    """
    AABB bbox to oriented bounding box
    """
    minx, miny, minz, maxx, maxy, maxz = np.arange(6)
    corner_index = np.array(
        [
            minx,
            miny,
            minz,
            maxx,
            miny,
            minz,
            maxx,
            maxy,
            minz,
            minx,
            maxy,
            minz,
            minx,
            miny,
            maxz,
            maxx,
            miny,
            maxz,
            maxx,
            maxy,
            maxz,
            minx,
            maxy,
            maxz,
        ]
    ).reshape((-1, 3))

    corners = AABB.reshape(-1)[corner_index]
    return corners
