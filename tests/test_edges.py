"""Loose edges (Mesh.edges): PLY's edge element (Blender's layout), OBJ line strips, .blend loose edges,
warnings elsewhere."""

import numpy as np
import pytest

import sceneport
from sceneport.interop.blend import run_in_blender
from sceneport.scene import Mesh, Node, Primvar, Scene

# Two polylines (0-1-2 and 3-4) and no faces, like hair strands.
VERTICES = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0]]
EDGES = [[0, 1], [1, 2], [3, 4]]


def lines() -> Scene:
    mesh = Mesh("lines", VERTICES, [], [], edges=EDGES)
    return Scene(nodes=[Node("lines", mesh=mesh)], meters_per_unit=1.0)


def test_edges_are_validated():
    mesh = Mesh("lines", VERTICES, [], [], edges=[[0, 5]])
    with pytest.raises(ValueError, match="edge vertex index out of range"):
        mesh.validate()


@pytest.mark.parametrize("ascii", [False, True])
def test_ply_edges_roundtrip(tmp_path, ascii):
    sceneport.save(lines(), tmp_path / "lines.ply", ascii=ascii)
    header = (tmp_path / "lines.ply").read_bytes().split(b"end_header")[0].decode()
    assert "element edge 3\nproperty int vertex1\nproperty int vertex2" in header
    (mesh,) = sceneport.load(tmp_path / "lines.ply").meshes
    np.testing.assert_array_equal(mesh.vertices, VERTICES)
    np.testing.assert_array_equal(mesh.edges, EDGES)
    assert mesh.n_faces == 0


def test_ply_edges_with_faces_and_joined_meshes(tmp_path):
    quad = Mesh("quad", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [4], [0, 1, 2, 3], edges=[[0, 2]])
    scene = Scene(nodes=[Node("quad", mesh=quad), *lines().nodes], meters_per_unit=1.0)
    with pytest.warns(UserWarning, match="joined"):
        sceneport.save(scene, tmp_path / "both.ply")
    (mesh,) = sceneport.load(tmp_path / "both.ply").meshes
    np.testing.assert_array_equal(mesh.edges, [[0, 2], *(np.array(EDGES) + 4)])
    np.testing.assert_array_equal(mesh.face_vertex_indices, [0, 1, 2, 3])


def test_ply_vertex_uvs_keep_edges(tmp_path):
    # A quad with a UV seam (vertex 0 has two UVs) and an edge to a vertex no face uses (4).
    uvs = Primvar(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]), "faceVarying", np.array([0, 1, 2, 3, 4, 2, 3]))
    mesh = Mesh("m", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [5, 5, 5]], [4, 3], [0, 1, 2, 3, 0, 2, 3],
                uvs={"UVMap": uvs}, edges=[[0, 4], [1, 2]])  # fmt: skip
    with pytest.warns(UserWarning, match="split vertices"):
        sceneport.save(Scene(nodes=[Node("m", mesh=mesh)], meters_per_unit=1.0), tmp_path / "m.ply", uvs="vertex")
    (back,) = sceneport.load(tmp_path / "m.ply").meshes
    np.testing.assert_array_equal(back.vertices[back.edges], np.array(mesh.vertices)[mesh.edges])


def test_obj_line_strips_roundtrip(tmp_path):
    sceneport.save(lines(), tmp_path / "lines.obj")
    assert [l for l in (tmp_path / "lines.obj").read_text().splitlines() if l.startswith("l ")] == ["l 1 2 3", "l 4 5"]
    (mesh,) = sceneport.load(tmp_path / "lines.obj").meshes
    np.testing.assert_array_equal(mesh.vertices, VERTICES)
    np.testing.assert_array_equal(mesh.edges, EDGES)
    assert mesh.n_faces == 0


def test_obj_edges_with_faces(tmp_path):
    # Unchained edges get a line each; a second object's indices are global.
    quad = Mesh("quad", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 2, 0]], [4], [0, 1, 2, 3], edges=[[3, 4], [0, 2]])
    scene = Scene(nodes=[Node("quad", mesh=quad), *lines().nodes], meters_per_unit=1.0)
    sceneport.save(scene, tmp_path / "both.obj")
    assert [l for l in (tmp_path / "both.obj").read_text().splitlines() if l.startswith("l ")] == ["l 4 5", "l 1 3", "l 6 7 8", "l 9 10"]
    back = {m.name: m for m in sceneport.load(tmp_path / "both.obj").meshes}
    np.testing.assert_array_equal(back["quad"].edges, [[3, 4], [0, 2]])
    np.testing.assert_array_equal(back["quad"].face_vertex_indices, [0, 1, 2, 3])
    np.testing.assert_array_equal(back["lines"].edges, EDGES)


def test_blender_loose_edges(blender, tmp_path):
    quad = Mesh("quad", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 2, 0]], [4], [0, 1, 2, 3], edges=[[2, 4]])
    scene = Scene(nodes=[Node("quad", mesh=quad), *lines().nodes], meters_per_unit=1.0)
    sceneport.save(scene, tmp_path / "edges.blend", blender=blender)
    objects = {o["name"]: o for o in run_in_blender("inspect_blend", {"path": str(tmp_path / "edges.blend")}, blender=blender)["objects"]}
    assert {tuple(sorted(e)) for e in objects["lines"]["edges"]} == {tuple(e) for e in EDGES}
    assert {tuple(sorted(e)) for e in objects["quad"]["edges"]} == {(0, 1), (1, 2), (2, 3), (0, 3), (2, 4)}


def uv_quad_with_edge() -> Mesh:
    # A quad with per-corner UVs, a material slot per face and a loose edge to a fifth vertex.
    uvs = Primvar(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), "faceVarying", np.array([0, 1, 2, 3]))
    return Mesh("quad", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 2, 0]], [4], [0, 1, 2, 3],
                uvs={"UVMap": uvs}, edges=[[2, 4]])  # fmt: skip


def test_fbx_edges_are_two_vertex_polygons(tmp_path):
    scene = Scene(nodes=[Node("quad", mesh=uv_quad_with_edge()), *lines().nodes])
    sceneport.save(scene, tmp_path / "edges.fbx")
    back = {m.name: m for m in sceneport.load(tmp_path / "edges.fbx").meshes}
    np.testing.assert_array_equal(back["quad"].face_vertex_indices, [0, 1, 2, 3])
    np.testing.assert_array_equal(back["quad"].edges, [[2, 4]])
    np.testing.assert_array_equal(back["quad"].corner_values(back["quad"].uvs["UVMap"]), [[0, 0], [1, 0], [1, 1], [0, 1]])
    np.testing.assert_array_equal(back["lines"].edges, EDGES)
    assert back["lines"].n_faces == 0


def test_blender_imports_fbx_edges(blender, tmp_path):
    scene = Scene(nodes=[Node("quad", mesh=uv_quad_with_edge()), *lines().nodes])
    sceneport.save(scene, tmp_path / "edges.fbx")
    run_in_blender("import_fbx", {"fbx": str(tmp_path / "edges.fbx"), "path": str(tmp_path / "ref.blend")}, blender=blender)
    objects = {o["name"]: o for o in run_in_blender("inspect_blend", {"path": str(tmp_path / "ref.blend")}, blender=blender)["objects"]}
    assert {tuple(sorted(e)) for e in objects["lines"]["edges"]} == {tuple(e) for e in EDGES}
    assert len(objects["lines"]["face_vertex_counts"]) == 0
    assert {tuple(sorted(e)) for e in objects["quad"]["edges"]} == {(0, 1), (1, 2), (2, 3), (0, 3), (2, 4)}
    assert list(objects["quad"]["face_vertex_counts"]) == [4]


def test_usd_edges_are_linear_curves(tmp_path):
    from pxr import Usd, UsdGeom

    sceneport.save(lines(), tmp_path / "lines.usda")
    stage = Usd.Stage.Open(str(tmp_path / "lines.usda"))
    (prim,) = [p for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves)]
    curves = UsdGeom.BasisCurves(prim)
    assert curves.GetTypeAttr().Get() == "linear" and list(curves.GetCurveVertexCountsAttr().Get()) == [3, 2]
    (mesh,) = sceneport.load(tmp_path / "lines.usda").meshes
    np.testing.assert_array_equal(mesh.vertices, VERTICES)
    np.testing.assert_array_equal(mesh.edges, EDGES)


def test_usd_edges_beside_faces(tmp_path):
    with pytest.warns(UserWarning, match="BasisCurves prim beside the mesh"):
        sceneport.save(Scene(nodes=[Node("quad", mesh=uv_quad_with_edge())]), tmp_path / "quad.usda")
    meshes = [m for node, _ in sceneport.load(tmp_path / "quad.usda").walk() if (m := node.mesh) is not None]
    quad, edges = sorted(meshes, key=lambda m: m.n_faces, reverse=True)
    assert quad.n_faces == 1 and quad.edges is None
    np.testing.assert_array_equal(edges.vertices[edges.edges], [[[1, 1, 0], [2, 2, 0]]])


def test_blender_imports_usd_curves(blender, tmp_path):
    sceneport.save(lines(), tmp_path / "lines.usda")
    run_in_blender("import_usd", {"usd": str(tmp_path / "lines.usda"), "path": str(tmp_path / "ref.blend")}, blender=blender)
    (obj,) = run_in_blender("inspect_blend", {"path": str(tmp_path / "ref.blend")}, blender=blender)["objects"]
    assert obj["type"] == "CURVES" and list(obj["curve_sizes"]) == [3, 2]
    np.testing.assert_allclose(obj["curve_points"], VERTICES)
