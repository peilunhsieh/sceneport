"""Shared export helpers: meshes baked into world space (OBJ, PLY) and texture file paths."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
from numpy.typing import NDArray

from ..scene.material import AssetPath
from ..scene.splats import GaussianSplats
from ..scene.types import Mesh, Node, Primvar, Scene


def warn_dropped(scene: Scene, format_name: str, *, materials: bool = True, splats: bool = True) -> None:
    """Warn once about scene data a geometry-only format can't hold (`materials=False`: it holds
    materials; `splats=False`: it holds Gaussian splats)."""
    meshes = scene.meshes
    dropped = [
        what
        for what, present in (
            ("blend shapes", any(m.blend_shapes for m in meshes)),
            ("skins", any(m.skin is not None for m in meshes)),
            ("vertex groups", any(m.vertex_groups for m in meshes)),
            ("animation", bool(scene.animations)),  # includes per-vertex (point sample) animation
            ("lights", any(node.light is not None for node, _ in scene.walk())),
            ("Gaussian splats", splats and any(node.splats is not None for node, _ in scene.walk())),
            ("materials", materials and (bool(scene.materials) or any(node.materials for node, _ in scene.walk()))),
        )
        if present
    ]
    if dropped:
        warnings.warn(f"{format_name} can't hold {', '.join(dropped)}; they are not written (meshes are baked as posed)")


def check_render(scene: Scene) -> Node | None:
    """Validate the render settings and return the camera node rendered (None without a camera), warning
    when the image's aspect isn't the camera's film aspect: formats fit the film to the image differently."""
    scene.validate_render()
    camera = scene.render_camera()
    if scene.render is not None and camera is not None:
        film = camera.camera.horizontal_aperture / camera.camera.vertical_aperture
        if not np.isclose(scene.render.aspect_ratio, film, rtol=1e-3):
            warnings.warn(f"render: the image's aspect ({scene.render.aspect_ratio:.4g}) isn't camera {camera.name!r}'s "
                          f"film aspect ({film:.4g}); Blender and FBX keep the film's width, USD expands the film to "
                          "cover the image")  # fmt: skip
    return camera


def warn_splats(scene: Scene, format_name: str) -> None:
    """Warn that the format's writer doesn't write Gaussian splats (yet), so they aren't dropped silently."""
    if any(node.splats is not None for node, _ in scene.walk()):
        warnings.warn(f"the {format_name} writer doesn't write Gaussian splats; they are not written")


def warn_vertex_groups(scene: Scene, format_name: str) -> None:
    """Warn that the format has no vertex groups (only skin weights), so they aren't dropped silently."""
    if any(m.vertex_groups for m in scene.meshes):
        warnings.warn(f"{format_name} can't hold vertex groups; they are not written")


def edge_strips(edges: NDArray) -> list[NDArray[np.int64]]:
    """The edges, in order, as strips of vertex indices (OBJ line strips, USD linear curves): an edge
    starting where the one before it ended continues that strip, so a strand of K vertices written as
    its K - 1 edges in order is one strip."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if not len(edges):
        return []
    starts = np.flatnonzero(np.concatenate([[True], edges[1:, 0] != edges[:-1, 1]]))
    ends = np.append(starts[1:], len(edges))
    return [np.concatenate([edges[a : a + 1, 0], edges[a:b, 1]]) for a, b in zip(starts, ends)]


def strip_edges(counts: NDArray) -> NDArray[np.int64]:
    """(E, 2) edges between consecutive vertices of strips stored one after another, `counts` vertices each."""
    counts = np.asarray(counts, dtype=np.int64)
    last = np.cumsum(counts) - 1  # each strip's last vertex starts no edge
    starts = np.setdiff1d(np.arange(int(counts.sum())), last[counts > 0])
    return np.column_stack([starts, starts + 1])


def unit_scale(scene: Scene, meters_per_unit: float | None) -> float:
    """Factor from the scene's units to `meters_per_unit` (None: keep the scene's units)."""
    if meters_per_unit is None:
        return 1.0
    if meters_per_unit <= 0:
        raise ValueError(f"meters_per_unit must be positive, got {meters_per_unit}")
    return scene.meters_per_unit / meters_per_unit


def mesh_in_world(scene: Scene, scale: float = 1.0) -> Iterator[tuple[Node, Mesh, NDArray, Primvar | None]]:
    """(node, mesh, world-space vertices, world-space normals) for every mesh node.

    Blend shapes are applied at their default weights and skinned meshes are posed
    by the scene's current joint transforms. Normals are transformed by the node's
    (or, when skinned, the bind) matrix and renormalized. Vertices are multiplied
    by `scale` (e.g. unit_scale's factor).
    """
    world = scene.world_matrices()
    for node, matrix in world.items():
        mesh = node.mesh
        if mesh is None:
            continue
        if mesh.skin is not None:
            vertices = mesh.skinned_vertices(mesh.skin.joint_world(scene))
            matrix = mesh.skin.geom_bind
        else:
            matrix = matrix @ node.transform.geometric_matrix()
            vertices = mesh.deformed_vertices() @ matrix[:3, :3].T + matrix[:3, 3]
        normals = None
        if mesh.normals is not None:
            inverse_transpose = np.linalg.inv(matrix[:3, :3]).T
            values = mesh.normals.values @ inverse_transpose.T
            values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-300)
            normals = Primvar(values, mesh.normals.interpolation, mesh.normals.indices)
        yield node, mesh, vertices * scale if scale != 1.0 else vertices, normals


def splats_in_world(scene: Scene, scale: float = 1.0) -> Iterator[tuple[Node, GaussianSplats]]:
    """(node, its splats mapped to world space, then multiplied by `scale`) for every splat node.
    View-dependent (SH degree > 0) colors turn with the splats; warns when the node's matrix also
    skews or scales unevenly, where that is only approximate."""
    for node, matrix in scene.world_matrices().items():
        if node.splats is None:
            continue
        matrix = matrix @ node.transform.geometric_matrix()
        matrix = np.diag([scale, scale, scale, 1.0]) @ matrix
        linear = matrix[:3, :3]
        uniform = abs(np.cbrt(np.linalg.det(linear)))
        if node.splats.sh_degree > 0 and not np.allclose(linear @ linear.T, uniform**2 * np.eye(3), atol=1e-9 * max(uniform**2, 1e-300)):
            warnings.warn(f"{node.name!r}: its splats are skewed or scaled unevenly into world space, so their "
                          "view-dependent (SH degree > 0) colors only approximately follow")  # fmt: skip
        yield node, node.splats if np.allclose(matrix, np.eye(4)) else node.splats.transformed(matrix)


def texture_path(
    asset: AssetPath,
    directory: str | os.PathLike | None,
    *,
    content: bytes | None = None,
    fallback_name: str = "texture.png",
    drop_missing: bool = False,
) -> str | None:
    """How a file written to `directory` should refer to the texture `asset`.

    Relative to `directory` when the texture is on disk; for an image only
    embedded in the source (FBX `content`), the bytes are written to
    `directory`/textures and that path is returned; otherwise the path as
    authored (None with `drop_missing`). Forward slashes throughout.
    """
    authored = asset.path.replace("\\", "/")
    if directory is None:
        return authored
    if asset.resolved and os.path.isfile(asset.resolved):
        try:
            return os.path.relpath(asset.resolved, directory).replace(os.sep, "/")
        except ValueError:  # another drive
            return asset.resolved.replace(os.sep, "/")
    if content:
        name = os.path.basename(authored) or fallback_name
        target = Path(directory) / "textures" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        return f"textures/{name}"
    return None if drop_missing else authored
