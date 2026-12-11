"""The scene file: it loads on its own, and it does not drift.

The scene the task runs in is described by one MJCF file. MuJoCo can load it
without any of this package, and the two files it includes are written from
their sources, so they cannot say something different from the code.
"""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import pytest

from walkbaby.scene import assemble
from walkbaby.scene import fragments
from walkbaby.scene import ground
from walkbaby.scene import so101
from walkbaby.scene import trash


@pytest.fixture(scope="module")
def scene_file_model() -> mujoco.MjModel:
    """The scene file, loaded the way MuJoCo loads it: on its own."""
    return mujoco.MjModel.from_xml_path(str(assemble.SCENE_XML))


def _canonical(element: ET.Element) -> bytes:
    """The element as bytes, without the whitespace a writer adds."""
    copy_of = copy.deepcopy(element)
    for node in copy_of.iter():
        if isinstance(node.tag, str):
            node.text = (node.text or "").strip() or None
            node.tail = (node.tail or "").strip() or None
    return ET.tostring(copy_of)


def test_the_scene_file_loads_on_its_own(scene_file_model):
    """MuJoCo has to be able to load the scene without this package."""
    model = scene_file_model
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()) >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.BODY_NAME) >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, assemble.CUBE_BODY) >= 0
    cameras = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)
    ]
    assert cameras == [so101.WRIST_CAMERA]
    assert model.nlight == 2


def test_the_scene_file_carries_the_contact_sensors(scene_file_model):
    """The grasp and the collision sensors are declared in the file."""
    names = [
        mujoco.mj_id2name(scene_file_model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        for i in range(scene_file_model.nsensor)
    ]
    assert [n for n in names if n.startswith(assemble.GRASP_SENSOR_PREFIX)]
    assert [n for n in names if n.startswith(assemble.COLLISION_SENSOR_PREFIX)]


def test_the_generated_fragments_are_up_to_date():
    """The included files have to say what the code believes."""
    for path, content in fragments.checked_in_files().items():
        assert path.exists(), f"{path} is missing"
        assert path.read_text(encoding="utf-8") == content, (
            f"{path} is out of date: run scripts/generate_scene_fragments.py"
        )


def test_the_arm_fragment_is_the_vendored_arm():
    """The arm in the scene has to be the arm that is vendored."""
    vendored = ET.parse(so101.SO101_XML).getroot()
    fragment = ET.parse(fragments.ARM_FRAGMENT).getroot()
    for section in ("default", "worldbody", "actuator"):
        source = [child for child in vendored if child.tag == section]
        written = [child for child in fragment if child.tag == section]
        assert len(source) == len(written) == 1, section
        assert _canonical(source[0]) == _canonical(written[0]), section
    # The meshes are not in the fragment: MuJoCo looks for an included file's
    # assets in the wrong place when the scene is loaded by a relative path.
    assert not [child for child in fragment if child.tag == "asset"]


def test_the_scene_file_carries_the_arm_assets():
    """The meshes and materials of the arm have to be the vendored ones."""
    vendored = ET.parse(so101.SO101_XML).getroot()
    scene = ET.parse(assemble.SCENE_XML).getroot()
    source = [child for child in vendored if child.tag == "asset"][0]
    expected = [child for child in source if child.tag in ("mesh", "material")]
    for mesh in source.findall("mesh"):
        # The path is relative to the scene file, not to the arm.
        mesh.set("file", f"so101/assets/{mesh.get('file')}")
    written = [
        child for child in scene.find("asset") if child.tag in ("mesh", "material")
    ]
    assert len(written) >= len(expected)
    for written_child, expected_child in zip(written, expected):
        assert _canonical(written_child) == _canonical(expected_child)


def test_the_scene_file_loads_by_a_relative_path():
    """A scene that only loads by an absolute path is a scene nobody opens."""
    relative = os.path.relpath(assemble.SCENE_XML, Path.cwd())
    model = mujoco.MjModel.from_xml_path(relative)
    assert model.ngeom > 0
    absolute = mujoco.MjModel.from_xml_path(str(assemble.SCENE_XML))
    assert absolute.ngeom == model.ngeom


def test_the_trash_fragment_matches_the_geometry_code():
    """The trash can in the scene has to be the one the code computes."""
    spec = trash.TrashSpec(design=trash.DEFAULT_DESIGN)
    root = ET.parse(trash.fragment_path(trash.DEFAULT_DESIGN)).getroot()
    body = root.find("body")
    assert body is not None
    assert body.get("name") == trash.BODY_NAME
    elements = list(body.findall("geom"))
    expected = trash.geoms(spec)
    assert len(elements) == len(expected)
    for element, geom in zip(elements, expected):
        assert element.get("name") == trash.geom_name(geom.name)
        assert element.get("type") == ("cylinder" if geom.shape == "cylinder" else "box")
        assert [float(v) for v in element.get("size").split()] == pytest.approx(geom.size)
        assert [float(v) for v in element.get("pos").split()] == pytest.approx(geom.position)
        assert [float(v) for v in element.get("rgba").split()] == pytest.approx(spec.color)
        assert element.get("material") == trash.MATERIAL_NAME


def test_the_scene_file_says_what_the_configuration_says(scene_file_model):
    """The file and the configuration describe the same scene."""
    config = assemble.SceneConfig()
    model = scene_file_model

    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, assemble.CUBE_GEOM)
    assert model.geom_size[cube] == pytest.approx((config.cube.size / 2.0,) * 3)
    assert model.geom_rgba[cube] == pytest.approx(config.cube.color)

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.BODY_NAME)
    assert model.body_pos[body][:2] == pytest.approx(config.trash.position)

    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name())
    material = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_MATERIAL, int(model.geom_matid[floor])
    )
    assert material == ground.material_name(config.ground_style)


def test_another_trash_design_is_a_scene_of_its_own():
    """A scene holds one trash can, so another design is another scene."""
    spec = trash.TrashSpec(design="low_front")
    model = assemble.build_model(assemble.SceneConfig(trash=spec))
    wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, trash.geom_name("wall_nx"))
    assert wall >= 0
    assert model.geom_size[wall][2] == pytest.approx(spec.depth / 4.0)
