"""Checks for the first Blender 3D habitat scene assets (2026-12-21)."""
import json
import os
import struct

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "assets", "habitat3d")


def _glb_json():
    path = os.path.join(ASSETS, "habitat3d.glb")
    with open(path, "rb") as handle:
        magic, version, _length = struct.unpack("<4sII", handle.read(12))
        assert magic == b"glTF" and version == 2
        chunk_len, chunk_type = struct.unpack("<I4s", handle.read(8))
        assert chunk_type == b"JSON"
        return json.loads(handle.read(chunk_len).decode("utf-8"))


def _png_size(path):
    with open(path, "rb") as handle:
        header = handle.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", header[16:24])


def test_room3d_files_exist_and_blend_is_present():
    assert os.path.getsize(os.path.join(ASSETS, "build_scene.py")) > 1000
    glb = os.path.join(ASSETS, "habitat3d.glb")
    blend = os.path.join(ASSETS, "habitat3d.blend")
    assert os.path.getsize(glb) > 100000
    assert os.path.getsize(blend) > 50000
    with open(blend, "rb") as handle:
        head = handle.read(4)
    # Blender 5.x writes zstd-compressed files; older formats start BLENDER.
    assert head == b"\x28\xb5\x2f\xfd" or head.startswith(b"BLEN")


def test_room3d_glb_has_the_required_objects_and_embedded_screens():
    data = _glb_json()
    names = {node.get("name") for node in data.get("nodes", [])}
    for required in ("TV_Screen", "Phone_Screen", "Button_TV",
                     "Button_Phone", "Floor", "Ceiling", "Wall_TV",
                     "Rug", "PhoneTable_Top", "Caregiver_Head",
                     "Bot_Spider_Root", "Bot_Cephalothorax", "Bot_Abdomen",
                     "Bot_Camera_Lens_L", "Bot_FootPad_F_L"):
        assert required in names, required
    assert sum(1 for name in names
               if str(name).startswith("Bot_FootPad_")) == 8
    assert sum(1 for name in names
               if str(name).startswith("Bot_Hip_")) == 8
    assert len(data.get("meshes", [])) >= 50
    assert len(data.get("images", [])) >= 2
    # No text objects or text-looking mesh names anywhere.
    for node in data.get("nodes", []):
        assert "text" not in str(node.get("name") or "").lower()


def test_room3d_screen_textures_have_referent_dimensions():
    assert _png_size(os.path.join(ASSETS, "textures", "tv_screen.png")) == (
        640, 360)
    assert _png_size(os.path.join(ASSETS, "textures",
                                  "phone_screen.png")) == (360, 640)


def test_freecad_model_and_engineering_drawing_exist():
    fc_dir = os.path.join(ASSETS, "freecad")
    fcstd = os.path.join(fc_dir, "habitat3d_spider.FCStd")
    step = os.path.join(fc_dir, "habitat3d_spider.step")
    assert os.path.getsize(fcstd) > 50000
    import zipfile
    with zipfile.ZipFile(fcstd) as archive:
        gui = archive.read("GuiDocument.xml").decode("utf-8", "replace")
    # Headless FreeCAD saves every object with Visibility=False and opens blank
    # in the GUI; the shipped file must contain GUI view data.
    assert 'ViewProviderData Count="246"' in gui
    assert os.path.getsize(step) > 200000
    with open(step, "rb") as handle:
        head = handle.read(4000)
    assert head.startswith(b"ISO-10303-21;")
    assert b"MANIFOLD_SOLID_BREP" in head or b"ADVANCED_BREP_SHAPE" in head
    drawing_png = os.path.join(ASSETS, "drawings", "engineering_drawing.png")
    drawing_pdf = os.path.join(ASSETS, "drawings", "engineering_drawing.pdf")
    assert _png_size(drawing_png) == (2400, 1700)
    assert os.path.getsize(drawing_pdf) > 50000
    assert os.path.getsize(os.path.join(ASSETS,
                                         "build_freecad_model.py")) > 1000
