"""Build the first Blender 3D version of Animaculum's Habitat room.

Coordinate system matches core/habitat.py, in metres, Z up:
    room interior x 0..6.0, y 0..5.2, z 0..2.8
    television on the y=0 wall at (3.0, 0.10), screen 2.05 x 1.18 m
    console under it with the two coloured buttons at (2.45, 0.72) and
    (3.55, 0.72), television button blue, phone button orange
    phone at (5.12, 1.95), screen 0.32 x 0.56 m, on a small side table
    caregiver at (4.62, 2.86), about 1.78 m tall
    default camera at the agent eye (3.0, 4.05, 1.55), facing -Y, 74 deg FOV

There is no text and no lettering anywhere in the scene: the two screens
show only the red ball and the outdoor scene, matching Habitat's generated
programmes.  The GLB is exported for a future renderer; the two preview
renders are written to the path passed with --preview-dir.

Run from the repository root:
    blender -b --factory-startup -P assets/habitat3d/build_scene.py -- \
        assets/habitat3d/habitat3d.blend assets/habitat3d/habitat3d.glb \
        Diary/evidence-room3d-2026-12-21
"""
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def srgb_linear(c):
    """0..255 sRGB channel -> linear float, so rendered colours match."""
    c = max(0.0, min(255.0, float(c))) / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_rgb(rgb):
    return tuple(srgb_linear(v) for v in rgb)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                       bpy.data.cameras, bpy.data.lights, bpy.data.images):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def make_material(name, rgb, roughness=0.65, metallic=0.0,
                  emission_rgb=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*linear_rgb(rgb), 1.0)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    mat.diffuse_color = (*linear_rgb(rgb), 1.0)
    if emission_rgb is not None and emission_strength > 0.0:
        key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        bsdf.inputs[key].default_value = (*linear_rgb(emission_rgb), 1.0)
        bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    return mat


def screen_material(name, image_path, emission_strength=1.2):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Base Color"].default_value = (0.01, 0.01, 0.01, 1.0)
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image_path, check_existing=True)
    tex.image.pack()
    tex.interpolation = "Linear"
    ekey = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
    links.new(tex.outputs["Color"], bsdf.inputs[ekey])
    bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    mat.diffuse_color = (0.8, 0.7, 0.5, 1.0)
    return mat


def cube(name, loc, dims, mat, bevel=0.0, rotation=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = float(bevel)
        mod.segments = 2
        mod.limit_method = "ANGLE"
    return obj


def cylinder(name, loc, radius, depth, mat, vertices=48, bevel=0.0,
             rotation=(0.0, 0.0, 0.0), smooth=False):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=radius, depth=depth, location=loc,
        rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = float(bevel)
        mod.segments = 2
        mod.limit_method = "ANGLE"
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    return obj


def sphere(name, loc, radius, mat, scale=(1.0, 1.0, 1.0), segments=32,
           rings=16):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def screen_quad(name, center, width, height, mat, facing_target):
    """Vertical screen plane; local +Y normal, rotated toward target XY."""
    w, h = float(width) / 2.0, float(height) / 2.0
    verts = [(-w, 0.0, -h), (-w, 0.0, h),
             (w, 0.0, h), (w, 0.0, -h)]
    faces = [(0, 1, 2, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    # viewer faces the local +Y normal, so local -X is on their right:
    # flip U so the screen image is not mirrored left-to-right.
    coords = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    for loop, coord in zip(mesh.loops, coords):
        uv.data[loop.index].uv = coord
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center
    dx = float(facing_target[0]) - float(center[0])
    dy = float(facing_target[1]) - float(center[1])
    obj.rotation_euler = (0.0, 0.0, math.atan2(-dx, dy))
    obj.data.materials.append(mat)
    return obj


def face_rotation_z(src_xy, dst_xy):
    """Rotate an object whose front is local +Y to face dst from src."""
    dx = float(dst_xy[0]) - float(src_xy[0])
    dy = float(dst_xy[1]) - float(src_xy[1])
    return math.atan2(-dx, dy)


def rrect_block(name, loc, dims, mat, bevel=0.0, rz=0.0):
    return cube(name, loc, dims, mat, bevel=bevel, rotation=(0.0, 0.0, rz))


def add_room(mats):
    W, D, H = 6.0, 5.2, 2.8
    # shell walls with 0.15 m thickness behind the interior faces
    cube("Wall_TV", (W / 2, -0.075, H / 2), (W + 0.30, 0.15, H), mats["wall_tv"])
    cube("Wall_Back", (W / 2, D + 0.075, H / 2),
         (W + 0.30, 0.15, H), mats["wall_side"])
    cube("Wall_Left", (-0.075, D / 2, H / 2),
         (0.15, D, H), mats["wall_side"])
    cube("Wall_Right", (W + 0.075, D / 2, H / 2),
         (0.15, D, H), mats["wall_side"])
    cube("Floor", (W / 2, D / 2, -0.035), (W + 0.30, D + 0.30, 0.07),
         mats["floor"])
    cube("Ceiling", (W / 2, D / 2, H + 0.035),
         (W + 0.30, D + 0.30, 0.07), mats["ceiling"])

    # dark baseboards along the four interior walls
    bh, bt = 0.11, 0.018
    cube("Baseboard_TV", (W / 2, 0.009, bh / 2),
         (W, bt, bh), mats["baseboard"])
    cube("Baseboard_Back", (W / 2, D - 0.009, bh / 2),
         (W, bt, bh), mats["baseboard"])
    cube("Baseboard_Left", (0.009, D / 2, bh / 2),
         (bt, D, bh), mats["baseboard"])
    cube("Baseboard_Right", (W - 0.009, D / 2, bh / 2),
         (bt, D, bh), mats["baseboard"])

    # a small muted rug in the middle of the room
    cube("Rug", (3.0, 2.55, 0.008), (2.7, 1.85, 0.016),
         mats["rug"], bevel=0.02)

    # ceiling light panel (warm), plus a darker trim frame
    cube("CeilingLight_Frame", (3.0, 2.6, H - 0.025),
         (1.96, 1.06, 0.035), mats["trim"])
    cube("CeilingLight_Panel", (3.0, 2.6, H - 0.045),
         (1.80, 0.90, 0.02), mats["ceiling_light"])


def add_tv(mats):
    # black wall-mounted body; inner face at y=0.10
    cube("TV_Body", (3.0, 0.075, 1.51), (2.24, 0.07, 1.36),
         mats["black"], bevel=0.025)
    # subtle dark bezel lip in front of the body edges
    cube("TV_Bezel_Top", (3.0, 0.115, 2.115), (2.20, 0.025, 0.045),
         mats["bezel"], bevel=0.008)
    cube("TV_Bezel_Bottom", (3.0, 0.115, 0.905), (2.20, 0.025, 0.045),
         mats["bezel"], bevel=0.008)
    cube("TV_Bezel_Left", (1.90, 0.115, 1.51), (0.045, 0.025, 1.25),
         mats["bezel"], bevel=0.008)
    cube("TV_Bezel_Right", (4.10, 0.115, 1.51), (0.045, 0.025, 1.25),
         mats["bezel"], bevel=0.008)
    # glowing screen: 2.05 x 1.18 m at y=0.10 facing the room (+Y)
    screen_quad("TV_Screen", (3.0, 0.125, 1.51), 2.05, 1.18,
                mats["tv_screen"], (3.0, 6.0))
    # tiny wall bracket behind the body
    cube("TV_Bracket", (3.0, 0.025, 1.51), (0.55, 0.04, 0.35),
         mats["trim"], bevel=0.01)


def add_console(mats):
    # low media console: collision footprint x 1.55..4.45, y 0.45..1.02
    cube("Console_Body", (3.0, 0.71, 0.40), (2.90, 0.56, 0.78),
         mats["wood_dark"], bevel=0.025)
    cube("Console_Top", (3.0, 0.69, 0.805), (2.96, 0.62, 0.055),
         mats["wood_top"], bevel=0.018)
    # four short legs
    for x in (1.68, 4.32):
        for y in (0.49, 0.93):
            cube("Console_Leg", (x, y, 0.06), (0.09, 0.09, 0.12),
                 mats["black"], bevel=0.02)
    # two cabinet door fronts (simple dark lines, no handles text)
    for x in (2.23, 3.77):
        cube("Console_Door", (x, 0.975, 0.41), (1.16, 0.02, 0.58),
             mats["wood_door"], bevel=0.012)
        cylinder("Console_Knob", (x + 0.38, 1.005, 0.46), 0.022, 0.035,
                 mats["brass"], rotation=(math.radians(90), 0, 0))
    # buttons at Habitat's (2.45, 0.72) and (3.55, 0.72), base_z 0.86
    for name, x, mat_key in (("Button_TV", 2.45, "button_tv"),
                             ("Button_Phone", 3.55, "button_phone")):
        cylinder(name + "_Base", (x, 0.72, 0.845), 0.205, 0.035,
                 mats["trim"], vertices=48, bevel=0.012)
        cylinder(name, (x, 0.72, 0.915), 0.165, 0.105,
                 mats[mat_key], vertices=48, bevel=0.028, smooth=True)
        # glowing ring under the cap so the colour reads at distance
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.172, minor_radius=0.012, major_segments=48,
            minor_segments=8, location=(x, 0.72, 0.868))
        ring = bpy.context.active_object
        ring.name = name + "_Ring"
        ring.data.materials.append(mats[mat_key + "_em"])
        for poly in ring.data.polygons:
            poly.use_smooth = True


def add_phone(mats):
    # small side table: collision-free, beside the right wall
    tx, ty = 5.12, 1.95
    table_top = 0.90
    cube("PhoneTable_Top", (tx, ty, table_top), (0.52, 0.46, 0.045),
         mats["wood_top"], bevel=0.025)
    cube("PhoneTable_Shelf", (tx, ty, 0.26), (0.42, 0.36, 0.03),
         mats["wood_dark"], bevel=0.015)
    for sx in (-0.20, 0.20):
        for sy in (-0.17, 0.17):
            cube("PhoneTable_Leg",
                 (tx + sx, ty + sy, (table_top - 0.02) / 2.0),
                 (0.045, 0.045, table_top - 0.03), mats["wood_dark"],
                 bevel=0.01)
    # little dock/cradle on the tabletop (phone bottom sits at z=0.98)
    cube("Phone_Dock", (tx, ty, table_top + 0.035),
         (0.30, 0.13, 0.05), mats["black"], bevel=0.015)
    # phone body 0.32 x 0.03 x 0.56, centre z=1.26 (base_z 0.98)
    target = (3.0, 4.05)        # default agent eye XY, so the screen reads
    rz = face_rotation_z((tx, ty), target)
    phone = cube("Phone_Body", (tx, ty, 1.26), (0.32, 0.035, 0.56),
                 mats["black"], bevel=0.025, rotation=(0, 0, rz))
    # small ear-piece/camera detail on the top front (black on black)
    # glowing screen 0.29 x 0.50 on the local +Y face
    screen_quad("Phone_Screen", (tx + 0.018 * math.sin(rz),
                                 ty + 0.018 * math.cos(rz), 1.26),
                0.29, 0.50, mats["phone_screen"], target)
    # push the screen just in front of the body along its normal
    normal = Vector((-math.sin(rz), math.cos(rz), 0.0))
    screen = bpy.data.objects["Phone_Screen"]
    screen.location = Vector((tx, ty, 1.26)) + normal * 0.020
    return phone


def add_caregiver(mats):
    cx, cy = 4.62, 2.86
    rz = face_rotation_z((cx, cy), (3.0, 4.05))

    def local_place(obj, lx, ly, lz):
        """Place a part built in the caregiver's local frame at (lx,ly,lz)."""
        c, s = math.cos(rz), math.sin(rz)
        ox = cx + lx * c - ly * s
        oy = cy + lx * s + ly * c
        obj.location = (ox, oy, lz)
        obj.rotation_euler = (0.0, 0.0, rz)
        return obj

    # shoes + legs (dark trousers)
    for side, lx in (("L", -0.115), ("R", 0.115)):
        leg = cylinder("Caregiver_Leg_" + side, (0, 0, 0), 0.075, 0.84,
                       mats["trouser"], vertices=32, bevel=0.022,
                       smooth=True)
        local_place(leg, lx, 0.0, 0.44)
        shoe = cube("Caregiver_Shoe_" + side, (0, 0, 0),
                    (0.15, 0.27, 0.09), mats["black"], bevel=0.025)
        local_place(shoe, lx, 0.045, 0.045)
    # torso (soft tapered cylinder) and hips
    body = cylinder("Caregiver_Torso", (0, 0, 0), 0.225, 0.62,
                    mats["shirt"], vertices=40, bevel=0.05, smooth=True)
    local_place(body, 0.0, 0.0, 1.17)
    hips = sphere("Caregiver_Hips", (0, 0, 0), 0.215, mats["trouser"],
                  scale=(1.0, 0.72, 0.42))
    local_place(hips, 0.0, 0.0, 0.87)
    # shoulders + arms hanging, hands visible
    shoulders = sphere("Caregiver_Shoulders", (0, 0, 0), 0.225,
                       mats["shirt"], scale=(1.12, 0.72, 0.36))
    local_place(shoulders, 0.0, 0.0, 1.43)
    for side, lx in (("L", -0.255), ("R", 0.255)):
        arm = cylinder("Caregiver_Arm_" + side, (0, 0, 0), 0.052, 0.54,
                       mats["shirt"], vertices=24, bevel=0.02, smooth=True)
        local_place(arm, lx, 0.0, 1.16)
        hand = sphere("Caregiver_Hand_" + side, (0, 0, 0), 0.058,
                      mats["skin"], scale=(0.9, 0.8, 1.15))
        local_place(hand, lx + (-0.01 if lx < 0 else 0.01), 0.015, 0.875)
    # neck, head, hair, eyes and nose
    neck = cylinder("Caregiver_Neck", (0, 0, 0), 0.06, 0.10,
                    mats["skin"], vertices=24, smooth=True)
    local_place(neck, 0.0, 0.0, 1.52)
    head = sphere("Caregiver_Head", (0, 0, 0), 0.14, mats["skin"],
                  scale=(0.92, 0.98, 1.08))
    local_place(head, 0.0, 0.0, 1.635)
    hair = sphere("Caregiver_Hair", (0, 0, 0), 0.145, mats["hair"],
                  scale=(0.96, 1.0, 0.88))
    local_place(hair, 0.0, -0.035, 1.68)
    for side, lx in (("L", -0.052), ("R", 0.052)):
        eye = sphere("Caregiver_Eye_" + side, (0, 0, 0), 0.023,
                     mats["eye_white"], scale=(1.0, 0.55, 1.0), segments=20,
                     rings=12)
        local_place(eye, lx, 0.132, 1.665)
        pupil = sphere("Caregiver_Pupil_" + side, (0, 0, 0), 0.011,
                       mats["black"], scale=(1.0, 0.5, 1.0), segments=16,
                       rings=8)
        local_place(pupil, lx, 0.153, 1.663)
    nose = sphere("Caregiver_Nose", (0, 0, 0), 0.023, mats["skin"],
                  scale=(0.8, 1.0, 1.15), segments=20, rings=12)
    local_place(nose, 0.0, 0.150, 1.615)


def add_lights_and_camera():
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.055, 0.060, 0.070, 1.0)
    bg.inputs["Strength"].default_value = 0.9

    # warm ceiling area light
    data = bpy.data.lights.new("Ceiling_Area", "AREA")
    data.energy = 170.0
    data.color = (1.0, 0.86, 0.70)
    data.shape = "RECTANGLE"
    data.size = 1.8
    data.size_y = 0.9
    light = bpy.data.objects.new("Ceiling_Area", data)
    bpy.context.collection.objects.link(light)
    light.location = (3.0, 2.6, 2.74)
    light.rotation_euler = (0.0, 0.0, 0.0)

    # cool-ish fill near the back/agent side so shadows keep detail
    fill = bpy.data.lights.new("Room_Fill", "AREA")
    fill.energy = 90.0
    fill.color = (0.78, 0.86, 1.0)
    fill.size = 2.0
    obj = bpy.data.objects.new("Room_Fill", fill)
    bpy.context.collection.objects.link(obj)
    obj.location = (3.0, 4.7, 2.3)
    obj.rotation_euler = (math.radians(-48), 0.0, 0.0)

    # omni ceiling light so the vertical walls also receive direct light
    omni = bpy.data.lights.new("Ceiling_Omni", "POINT")
    omni.energy = 190.0
    omni.color = (1.0, 0.88, 0.74)
    omni.shadow_soft_size = 0.28
    omni_obj = bpy.data.objects.new("Ceiling_Omni", omni)
    bpy.context.collection.objects.link(omni_obj)
    omni_obj.location = (3.0, 2.6, 2.52)

    # tiny warm spill from the televisions/phone screens
    spill = bpy.data.lights.new("TV_Spill", "POINT")
    spill.energy = 20.0
    spill.color = (1.0, 0.83, 0.62)
    spill.shadow_soft_size = 0.5
    obj2 = bpy.data.objects.new("TV_Spill", spill)
    bpy.context.collection.objects.link(obj2)
    obj2.location = (3.0, 0.35, 1.45)

    phone_spill = bpy.data.lights.new("Phone_Spill", "POINT")
    phone_spill.energy = 6.0
    phone_spill.color = (0.72, 0.82, 1.0)
    phone_spill.shadow_soft_size = 0.2
    obj3 = bpy.data.objects.new("Phone_Spill", phone_spill)
    bpy.context.collection.objects.link(obj3)
    obj3.location = (4.85, 2.12, 1.30)

    # agent camera: Habitat's default eye pose (3.0, 4.05, 1.55), -Y, 74 deg
    cam_data = bpy.data.cameras.new("Camera_Agent")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(74.0)
    cam_data.clip_start = 0.03
    cam_data.clip_end = 50.0
    cam = bpy.data.objects.new("Camera_Agent", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (3.0, 4.05, 1.55)
    cam.rotation_euler = (math.radians(90.0), 0.0, math.pi)

    # higher three-quarter overview for inspection and preview
    odata = bpy.data.cameras.new("Camera_Overview")
    odata.sensor_fit = "HORIZONTAL"
    odata.angle = math.radians(72.0)
    odata.clip_start = 0.05
    odata.clip_end = 50.0
    over = bpy.data.objects.new("Camera_Overview", odata)
    bpy.context.collection.objects.link(over)
    over.location = (1.05, 4.95, 2.55)
    target = Vector((3.05, 1.25, 1.08))
    over.rotation_euler = (target - over.location).to_track_quat(
        "-Z", "Y").to_euler()

    scene.camera = cam
    return cam, over


def setup_render():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.eevee.taa_render_samples = 24
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    scene.render.film_transparent = False


def render_previews(preview_dir, cam_agent, cam_over):
    scene = bpy.context.scene
    setup_render()
    os.makedirs(preview_dir, exist_ok=True)
    for cam, name, res in (
            (cam_agent, "agent_view.png", (800, 600)),
            (cam_over, "overview.png", (900, 650))):
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.filepath = os.path.join(preview_dir, name)
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)
    scene.camera = cam_agent


def main():
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    out_blend = os.path.abspath(args[0]) if len(args) > 0 else os.path.join(
        HERE, "habitat3d.blend")
    out_glb = os.path.abspath(args[1]) if len(args) > 1 else os.path.join(
        HERE, "habitat3d.glb")
    preview_dir = os.path.abspath(args[2]) if len(args) > 2 else os.path.join(
        REPO, "Diary", "evidence-room3d-2026-12-21")

    clear_scene()
    bpy.context.scene.name = "Habitat3D"
    mats = {
        "wall_tv": make_material("Wall_Warm", (92, 88, 80), 0.78),
        "wall_side": make_material("Wall_Side", (76, 74, 70), 0.80),
        "floor": make_material("Floor", (62, 52, 42), 0.55),
        "ceiling": make_material("Ceiling", (38, 37, 38), 0.85),
        "baseboard": make_material("Baseboard", (46, 43, 39), 0.55),
        "rug": make_material("Rug", (72, 80, 96), 0.95),
        "trim": make_material("Trim_Dark", (31, 30, 29), 0.45, metallic=0.3),
        "black": make_material("Black_Plastic", (16, 16, 18), 0.32),
        "bezel": make_material("Bezel", (20, 20, 22), 0.28, metallic=0.4),
        "wood_dark": make_material("Wood_Dark", (58, 43, 32), 0.5),
        "wood_top": make_material("Wood_Top", (84, 64, 47), 0.42),
        "wood_door": make_material("Wood_Door", (66, 49, 36), 0.5),
        "brass": make_material("Brass", (176, 132, 60), 0.32, metallic=0.85),
        "button_tv": make_material("Button_TV", (48, 70, 220), 0.32),
        "button_tv_em": make_material("Button_TV_Ring", (90, 120, 255), 0.3,
                                      emission_rgb=(90, 120, 255),
                                      emission_strength=2.0),
        "button_phone": make_material("Button_Phone", (220, 150, 45), 0.32),
        "button_phone_em": make_material("Button_Phone_Ring", (255, 190, 80),
                                         0.3, emission_rgb=(255, 190, 80),
                                         emission_strength=2.0),
        "ceiling_light": make_material("Ceiling_Light", (255, 244, 225),
                                       0.4, emission_rgb=(255, 244, 225),
                                       emission_strength=2.2),
        "skin": make_material("Skin", (176, 166, 156), 0.62),
        "shirt": make_material("Caregiver_Shirt", (92, 90, 88), 0.82),
        "trouser": make_material("Caregiver_Trousers", (40, 40, 46), 0.82),
        "hair": make_material("Caregiver_Hair", (58, 46, 38), 0.78),
        "eye_white": make_material("Eye_White", (235, 235, 235), 0.4),
    }
    mats["tv_screen"] = screen_material(
        "TV_Screen", os.path.join(HERE, "textures", "tv_screen.png"), 1.0)
    mats["phone_screen"] = screen_material(
        "Phone_Screen", os.path.join(HERE, "textures", "phone_screen.png"),
        1.0)

    add_room(mats)
    add_tv(mats)
    add_console(mats)
    add_phone(mats)
    add_caregiver(mats)
    cam_agent, cam_over = add_lights_and_camera()
    setup_render()

    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    try:
        bpy.context.preferences.filepaths.save_version = 0
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    try:
        bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB",
                                  export_apply=True)
        print("exported", out_glb)
    except Exception as exc:            # noqa: BLE001
        print("glb export failed:", exc)
    render_previews(preview_dir, cam_agent, cam_over)


if __name__ == "__main__":
    main()
