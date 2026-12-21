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
    for side, lx in (("L", -0.128), ("R", 0.128)):
        ear = sphere("Caregiver_Ear_" + side, (0, 0, 0), 0.035,
                     mats["skin"], scale=(0.55, 0.85, 1.0), segments=20,
                     rings=12)
        local_place(ear, lx, 0.0, 1.635)
        brow = sphere("Caregiver_Brow_" + side, (0, 0, 0), 0.030,
                      mats["hair"], scale=(1.15, 0.28, 0.22), segments=16,
                      rings=8)
        local_place(brow, lx * 0.42, 0.141, 1.705)
    mouth = sphere("Caregiver_Mouth", (0, 0, 0), 0.030, mats["mouth"],
                   scale=(1.1, 0.35, 0.30), segments=20, rings=10)
    local_place(mouth, 0.0, 0.139, 1.565)
    collar = cylinder("Caregiver_Collar", (0, 0, 0), 0.082, 0.035,
                      mats["collar"], vertices=28, bevel=0.012)
    local_place(collar, 0.0, 0.0, 1.485)



def segment(name, p1, p2, radius, mat, vertices=16):
    """A cylinder between two world points."""
    a, b = Vector(p1), Vector(p2)
    direction = b - a
    length = direction.length
    if length <= 1e-6:
        return None
    mid = (a + b) / 2.0
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=float(radius), depth=length, location=mid)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def add_picture(name, center, width, height, target_xy, style, mats):
    """Framed abstract/botanical print built in its own wall-aligned root."""
    w, h = float(width), float(height)
    rz = face_rotation_z((center[0], center[1]), target_xy)
    root = bpy.data.objects.new(name + "_Root", None)
    bpy.context.collection.objects.link(root)
    root.empty_display_size = 0.1
    root.location = center
    root.rotation_euler = (0.0, 0.0, rz)

    def part_cube(part_name, loc, dims, mat, rot=(0.0, 0.0, 0.0), bevel=0.0):
        obj = cube(name + "_" + part_name, (0.0, 0.0, 0.0), dims, mat,
                   bevel=bevel)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = rot
        return obj

    def part_cyl(part_name, loc, radius, depth, mat, rot=(0.0, 0.0, 0.0)):
        obj = cylinder(name + "_" + part_name, (0.0, 0.0, 0.0), radius,
                       depth, mat, vertices=32)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = rot
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def part_leaf(part_name, loc, scale, mat, rot_y=0.0):
        obj = sphere(name + "_" + part_name, (0.0, 0.0, 0.0), 1.0,
                     mat, scale=scale)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = (0.0, rot_y, 0.0)
        return obj

    border = 0.048
    # backing board, then frame bars slightly proud in front
    part_cube("Canvas", (0.0, 0.004, 0.0), (w - 0.02, 0.016, h - 0.02),
              mats["art_cream"], bevel=0.004)
    bar = 0.038
    for tag, loc, dims in (
            ("FrameTop", (0.0, 0.018, h / 2 - bar / 2),
             (w, 0.035, bar)),
            ("FrameBottom", (0.0, 0.018, -h / 2 + bar / 2),
             (w, 0.035, bar)),
            ("FrameLeft", (-w / 2 + bar / 2, 0.018, 0.0),
             (bar, 0.035, h - 2 * bar)),
            ("FrameRight", (w / 2 - bar / 2, 0.018, 0.0),
             (bar, 0.035, h - 2 * bar))):
        part_cube(tag, loc, dims, mats["frame_wood"], bevel=0.006)
    # inner lip
    lip = 0.012
    for tag, loc, dims in (
            ("LipTop", (0.0, 0.021, h / 2 - border),
             (w - 2 * border, 0.012, lip)),
            ("LipBottom", (0.0, 0.021, -h / 2 + border),
             (w - 2 * border, 0.012, lip)),
            ("LipLeft", (-w / 2 + border, 0.021, 0.0),
             (lip, 0.012, h - 2 * border)),
            ("LipRight", (w / 2 - border, 0.021, 0.0),
             (lip, 0.012, h - 2 * border))):
        part_cube(tag, loc, dims, mats["art_cream"], bevel=0.002)

    iw, ih = w - 2 * border - 0.02, h - 2 * border - 0.02
    face_y = 0.014
    if style == "botanical":
        part_cyl("Vase", (0.02, face_y, -ih * 0.33), 0.075, 0.012,
                 mats["art_rust"], rot=(math.radians(90), 0, 0))
        part_cyl("VaseRim", (0.02, face_y + 0.002, -ih * 0.33 + 0.09),
                 0.042, 0.010, mats["art_ochre"],
                 rot=(math.radians(90), 0, 0))
        stem_x = [(-0.03, 0.01, 0.02)]
        part_cube("Stem", (0.01, face_y + 0.001, 0.04),
                  (0.016, 0.008, ih * 0.58), mats["plant_dark"],
                  rot=(0, math.radians(-8), 0))
        part_cube("Stem2", (0.06, face_y + 0.002, 0.02),
                  (0.014, 0.008, ih * 0.45), mats["plant_dark"],
                  rot=(0, math.radians(22), 0))
        part_leaf("Leaf1", (-0.08, face_y + 0.004, ih * 0.20),
                  (0.105, 0.012, 0.155), mats["plant_green"],
                  rot_y=math.radians(34))
        part_leaf("Leaf2", (0.10, face_y + 0.004, ih * 0.13),
                  (0.115, 0.012, 0.165), mats["plant_green"],
                  rot_y=math.radians(-38))
        part_leaf("Leaf3", (-0.02, face_y + 0.004, ih * 0.31),
                  (0.085, 0.012, 0.145), mats["plant_dark"],
                  rot_y=math.radians(-10))
        part_leaf("Leaf4", (0.18, face_y + 0.003, ih * 0.03),
                  (0.08, 0.012, 0.12), mats["plant_green"],
                  rot_y=math.radians(-58))
        part_cyl("Sun", (-0.18, face_y + 0.002, ih * 0.25), 0.06, 0.008,
                 mats["art_ochre"], rot=(math.radians(90), 0, 0))
    elif style == "landscape":
        part_cyl("Sun", (iw * 0.22, face_y + 0.001, ih * 0.20), 0.085, 0.008,
                 mats["art_ochre"], rot=(math.radians(90), 0, 0))
        part_leaf("HillBack", (iw * 0.08, face_y + 0.003, -ih * 0.18),
                  (iw * 0.46, 0.010, ih * 0.30), mats["art_teal"])
        part_leaf("HillMid", (-iw * 0.20, face_y + 0.004, -ih * 0.27),
                  (iw * 0.42, 0.010, ih * 0.25), mats["art_navy"])
        part_leaf("HillFront", (iw * 0.22, face_y + 0.005, -ih * 0.36),
                  (iw * 0.34, 0.010, ih * 0.20), mats["art_rust"])
    else:  # geometry
        part_cyl("DiscNavy", (-iw * 0.14, face_y + 0.002, ih * 0.12),
                 0.145, 0.008, mats["art_navy"],
                 rot=(math.radians(90), 0, 0))
        part_cyl("DiscRust", (iw * 0.10, face_y + 0.004, -ih * 0.10),
                 0.13, 0.008, mats["art_rust"],
                 rot=(math.radians(90), 0, 0))
        part_cyl("DiscOchre", (iw * 0.21, face_y + 0.006, ih * 0.23),
                 0.065, 0.008, mats["art_ochre"],
                 rot=(math.radians(90), 0, 0))
        part_cube("Rule", (-iw * 0.04, face_y + 0.006, -ih * 0.25),
                  (iw * 0.55, 0.008, 0.016), mats["art_teal"],
                  rot=(0, math.radians(18), 0))
    return root


def add_floor_plant(mats, x, y):
    pot = cylinder("FloorPlant_Pot", (x, y, 0.17), 0.185, 0.32,
                   mats["terracotta"], vertices=32, bevel=0.025)
    cylinder("FloorPlant_Rim", (x, y, 0.335), 0.20, 0.035,
             mats["terracotta"], vertices=32, bevel=0.012)
    cylinder("FloorPlant_Soil", (x, y, 0.345), 0.165, 0.012,
             mats["soil"], vertices=32)
    # several stems and broad leaves reaching into the room
    leaves = [
        ("A", (x - 0.05, y + 0.02, 1.20), (-0.16, 0.04, 0.11),
         (0.12, -0.25)),
        ("B", (x + 0.22, y + 0.06, 1.05), (0.17, 0.05, 0.115),
         (0.14, 0.55)),
        ("C", (x + 0.06, y - 0.20, 1.30), (-0.11, -0.04, 0.11),
         (-0.22, -0.35)),
        ("D", (x - 0.24, y - 0.02, 0.86), (0.15, 0.05, 0.105),
         (0.10, -0.75)),
        ("E", (x + 0.18, y - 0.18, 1.46), (0.11, 0.04, 0.10),
         (-0.10, 0.70)),
        ("F", (x + 0.02, y + 0.18, 0.70), (0.13, 0.05, 0.105),
         (0.12, 0.15)),
    ]
    for tag, tip, scale, (tilt_x, tilt_z) in leaves:
        base = (x, y, 0.34)
        segment("FloorPlant_Stem_" + tag, base, tip, 0.016,
                mats["plant_dark"])
        leaf = sphere("FloorPlant_Leaf_" + tag, tip, 1.0,
                      mats["plant_green"] if tag in "ACE" else mats["plant_dark"],
                      scale=scale)
        leaf.rotation_euler = (tilt_x, tilt_z, math.radians(25))
        for poly in leaf.data.polygons:
            poly.use_smooth = True


def add_stem_pot(name, center, mat_pot, mat_leaf, mats, height=0.24):
    x, y, z = center
    cylinder(name + "_Pot", (x, y, z + 0.05), 0.07, 0.10, mat_pot,
             vertices=24, bevel=0.012)
    cylinder(name + "_Soil", (x, y, z + 0.102), 0.058, 0.008,
             mats["soil"], vertices=24)
    for i, (dx, dz, tilt) in enumerate(((-0.06, 0.14, -35), (0.055, 0.16, 35),
                                         (0.0, 0.19, 0))):
        tip = (x + dx, y + 0.01 * (i - 1), z + 0.10 + dz)
        segment("%s_Stem%d" % (name, i), (x, y, z + 0.10), tip, 0.008,
                mats["plant_dark"], vertices=10)
        leaf = sphere("%s_Leaf%d" % (name, i), tip, 1.0, mat_leaf,
                      scale=(0.038, 0.014, 0.075), segments=20, rings=12)
        leaf.rotation_euler = (0, math.radians(tilt), math.radians(20))
        for poly in leaf.data.polygons:
            poly.use_smooth = True


def add_book(name, loc, dims, mat_cover, mat_pages, mats, rz=0.0):
    x, y, z = loc
    w, d, h = dims
    cube(name + "_Cover", (x, y, z), (w, d, h), mat_cover, bevel=0.008,
         rotation=(0, 0, rz))
    # light page block visible along the fore-edge, inset slightly
    pages = cube(name + "_Pages", (x + 0.004 * math.sin(rz),
                                  y - 0.004 * math.cos(rz), z),
                 (w * 0.9, d * 0.92, h * 0.72), mat_pages,
                 rotation=(0, 0, rz))
    return pages


def add_decor(mats):
    W, D, H = 6.0, 5.2, 2.8
    # --- wooden floor boards: seams along Y and staggered end joints ---
    for x in (0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.4):
        cube("FloorSeam_%0.1f" % x, (x, D / 2, 0.002),
             (0.012, D - 0.02, 0.004), mats["floor_line"])
    for j, y in enumerate((0.72, 2.08, 3.44, 4.80)):
        for k, x in enumerate((0.9, 2.1, 3.3, 4.5, 5.7)):
            if (j + k) % 2 == 0:
                cube("FloorJoint_%d_%d" % (j, k), (x, y, 0.002),
                     (0.6, 0.012, 0.004), mats["floor_line"])
    # --- lower wall panelling / board-and-batten + chair rail ---
    cube("Wainscot_TV", (W / 2, 0.012, 0.475),
         (W, 0.024, 0.73), mats["wainscot"])
    cube("Wainscot_Back", (W / 2, D - 0.012, 0.475),
         (W, 0.024, 0.73), mats["wainscot"])
    cube("Wainscot_Left", (0.012, D / 2, 0.475),
         (0.024, D, 0.73), mats["wainscot"])
    cube("Wainscot_Right", (W - 0.012, D / 2, 0.475),
         (0.024, D, 0.73), mats["wainscot"])
    # vertical battens
    for x in (0.45, 1.15, 1.85, 2.55, 3.25, 3.95, 4.65, 5.35, 5.95):
        for tag, yy in (("TV", 0.028), ("Back", D - 0.028)):
            cube("Batten_%s_%0.2f" % (tag, x), (x, yy, 0.475),
                 (0.052, 0.022, 0.70), mats["wainscot_trim"])
    for y in (0.5, 1.3, 2.1, 2.9, 3.7, 4.5):
        for tag, xx in (("Left", 0.028), ("Right", W - 0.028)):
            cube("Batten_%s_%0.1f" % (tag, y), (xx, y, 0.475),
                 (0.022, 0.052, 0.70), mats["wainscot_trim"])
    # chair rail atop the panelling
    cube("ChairRail_TV", (W / 2, 0.028, 0.855),
         (W, 0.045, 0.045), mats["wood_top"], bevel=0.01)
    cube("ChairRail_Back", (W / 2, D - 0.028, 0.855),
         (W, 0.045, 0.045), mats["wood_top"], bevel=0.01)
    cube("ChairRail_Left", (0.028, D / 2, 0.855),
         (0.045, D, 0.045), mats["wood_top"], bevel=0.01)
    cube("ChairRail_Right", (W - 0.028, D / 2, 0.855),
         (0.045, D, 0.045), mats["wood_top"], bevel=0.01)
    # crown moulding at the ceiling line
    for tag, loc, dims in (
            ("Crown_TV", (W / 2, 0.035, 2.745), (W, 0.07, 0.07)),
            ("Crown_Back", (W / 2, D - 0.035, 2.745), (W, 0.07, 0.07)),
            ("Crown_Left", (0.035, D / 2, 2.745), (0.07, D, 0.07)),
            ("Crown_Right", (W - 0.035, D / 2, 2.745), (0.07, D, 0.07))):
        cube(tag, loc, dims, mats["molding"], bevel=0.018)
    # --- layered rug with border and a few subtle diamonds ---
    cube("Rug_Border", (3.0, 2.55, 0.008), (2.68, 1.84, 0.016),
         mats["rug_border"], bevel=0.02)
    cube("Rug_Field", (3.0, 2.55, 0.012), (2.42, 1.58, 0.012),
         mats["rug"], bevel=0.012)
    for j, y in enumerate((2.55,)):
        for i, x in enumerate((2.25, 3.0, 3.75)):
            cube("Rug_Diamond_%d" % i, (x, y, 0.019),
                 (0.22, 0.22, 0.006), mats["rug_accent"],
                 bevel=0.008, rotation=(0, 0, math.radians(45)))
    for i, x in enumerate((1.92, 4.08)):
        cube("Rug_SideMark_%d" % i, (x, 2.55, 0.019),
             (0.12, 0.12, 0.006), mats["rug_accent"],
             bevel=0.006, rotation=(0, 0, math.radians(45)))
    # --- framed art (no text/letters anywhere) ---
    add_picture("Art_Botanical", (1.08, 0.026, 1.66), 0.62, 0.80,
                (1.08, 3.0), "botanical", mats)
    add_picture("Art_Geometry", (5.06, 0.026, 1.66), 0.56, 0.72,
                (5.06, 3.0), "geometry", mats)
    add_picture("Art_Landscape", (0.026, 3.55, 1.65), 1.05, 0.74,
                (3.0, 3.55), "landscape", mats)
    add_picture("Art_Print", (5.974, 3.42, 1.82), 0.80, 0.58,
                (3.0, 3.42), "botanical", mats)
    add_picture("Art_Back", (4.55, D - 0.026, 1.65), 0.72, 0.58,
                (4.55, 3.0), "geometry", mats)
    # --- closed wooden door on the back wall (behind the default agent) ---
    cube("Door_Frame_Top", (1.25, D - 0.035, 2.13),
         (1.08, 0.07, 0.09), mats["door_trim"], bevel=0.012)
    cube("Door_Frame_L", (0.74, D - 0.035, 1.06),
         (0.08, 0.07, 2.12), mats["door_trim"], bevel=0.012)
    cube("Door_Frame_R", (1.76, D - 0.035, 1.06),
         (0.08, 0.07, 2.12), mats["door_trim"], bevel=0.012)
    cube("Door_Slab", (1.25, D - 0.022, 1.045),
         (0.94, 0.045, 2.06), mats["door_wood"], bevel=0.012)
    for tag, zc, hh in (("PanelTop", 1.55, 0.78),
                        ("PanelBottom", 0.55, 0.68)):
        cube("Door_" + tag, (1.25, D - 0.048, zc),
             (0.70, 0.016, hh), mats["wood_door"], bevel=0.018)
    knob = cylinder("Door_Knob", (1.62, D - 0.075, 1.02), 0.035, 0.06,
                    mats["brass"], vertices=24, rotation=(math.radians(90), 0, 0))
    cylinder("Door_KnobPlate", (1.62, D - 0.05, 1.02), 0.055, 0.012,
             mats["brass"], vertices=24, rotation=(math.radians(90), 0, 0))
    # --- console styling: small potted plant and books at the two ends ---
    add_stem_pot("ConsolePlant", (1.80, 0.64, 0.835),
                 mats["ceramic"], mats["plant_green"], mats, height=0.20)
    add_book("ConsoleBookA", (4.10, 0.64, 0.862), (0.28, 0.20, 0.045),
             mats["book_rust"], mats["pages"], mats, rz=math.radians(6))
    add_book("ConsoleBookB", (4.10, 0.64, 0.912), (0.25, 0.185, 0.040),
             mats["book_teal"], mats["pages"], mats, rz=math.radians(-6))
    # --- phone table lower shelf details ---
    add_book("PhoneBookA", (5.02, 1.98, 0.288), (0.20, 0.15, 0.035),
             mats["book_ochre"], mats["pages"], mats, rz=math.radians(18))
    add_stem_pot("PhonePlant", (5.27, 2.04, 0.275),
                 mats["ceramic"], mats["plant_green"], mats, height=0.16)
    # --- right-wall picture shelf with books and a ceramic vase ---
    cube("WallShelf", (W - 0.14, 3.42, 1.36), (0.24, 1.08, 0.045),
         mats["wood_top"], bevel=0.018)
    for j, y in enumerate((2.98, 3.86)):
        cube("ShelfBracket_%d" % j, (W - 0.08, y, 1.27),
             (0.05, 0.045, 0.17), mats["trim"], bevel=0.008)
    for j, (yy, hh, mm, rz) in enumerate((
            (3.06, 0.25, "book_rust", -4),
            (3.20, 0.22, "book_teal", 3),
            (3.33, 0.27, "book_navy", -2),
            (3.47, 0.21, "book_ochre", 5))):
        add_book("ShelfBook%d" % j, (W - 0.15, yy, 1.385 + hh / 2),
                 (0.15, 0.055, hh), mats[mm], mats["pages"], mats,
                 rz=math.radians(rz))
    # small vase on the shelf
    cylinder("ShelfVase", (W - 0.16, 3.78, 1.50), 0.065, 0.22,
             mats["ceramic"], vertices=28, bevel=0.03, smooth=True)
    cylinder("ShelfVaseNeck", (W - 0.16, 3.78, 1.63), 0.032, 0.07,
             mats["ceramic"], vertices=24, bevel=0.008)
    # --- tall floor plant by the left wall (balances the phone side) ---
    add_floor_plant(mats, 0.56, 2.58)
    # --- wooden floor lamp with a warm glowing shade ---
    lx, ly = 0.56, 3.62
    cylinder("Lamp_Base", (lx, ly, 0.025), 0.17, 0.05, mats["trim"],
             vertices=32, bevel=0.015)
    cylinder("Lamp_Pole", (lx, ly, 0.78), 0.022, 1.50, mats["brass"],
             vertices=20)
    cylinder("Lamp_Shade", (lx, ly, 1.60), 0.18, 0.28,
             mats["lamp_shade"], vertices=36, bevel=0.015)
    cylinder("Lamp_ShadeTop", (lx, ly, 1.745), 0.13, 0.015, mats["trim"],
             vertices=28)
    cylinder("Lamp_ShadeBottom", (lx, ly, 1.455), 0.192, 0.018,
             mats["trim"], vertices=36)

    # warm practical light from the floor lamp
    shade_light = bpy.data.lights.new("Lamp_Glow", "POINT")
    shade_light.energy = 28.0
    shade_light.color = (1.0, 0.78, 0.52)
    shade_light.shadow_soft_size = 0.16
    lamp_obj = bpy.data.objects.new("Lamp_Glow", shade_light)
    bpy.context.collection.objects.link(lamp_obj)
    lamp_obj.location = (lx, ly, 1.40)


def add_spider_bot(mats):
    """Engineering-style eight-legged biomimetic learner (rev A concept).

    Local frame: +Y forward, +X right, origin on floor. Root sits at Habitat's
    default agent pose (3.0, 4.05), facing -Y (TV). Chassis: two machined
    modules on a base plate with visible fasteners, bolted brackets and hex
    bolts, aluminium plates, anodised hubs, parallel actuators on the femurs,
    pantograph-like links, passive ankles and TPU foot pads. 8 identical legs
    (4 pairs, azimuth 38/70/108/142 deg from forward), 2 active DOF per leg
    (hip yaw + shoulder pitch) plus passive knee/ankle compliance.
    Dimension basis (mm): body 520 L x 340 W, hip axis z=300, shoulder z=300,
    knee z=435, ankle z=130, foot pad z=0, leg span ~1230; values also mirrored
    in make_engineering_drawing.py.
    """
    root = bpy.data.objects.new("Bot_Spider_Root", None)
    bpy.context.collection.objects.link(root)
    root.empty_display_size = 0.15
    root.location = (3.0, 4.05, 0.0)
    root.rotation_euler = (0.0, 0.0, math.pi)

    def lcube(name, loc, dims, mat, bevel=0.0, rot=(0.0, 0.0, 0.0)):
        obj = cube(name, (0.0, 0.0, 0.0), dims, mat, bevel=bevel)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = rot
        return obj

    def lcyl(name, loc, radius, depth, mat, rot=(0.0, 0.0, 0.0),
             vertices=24, bevel=0.0):
        obj = cylinder(name, (0.0, 0.0, 0.0), radius, depth, mat,
                       vertices=vertices, bevel=bevel, smooth=True)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = rot
        return obj

    def lsphere(name, loc, radius, mat, scale=(1.0, 1.0, 1.0)):
        obj = sphere(name, (0.0, 0.0, 0.0), radius, mat, scale=scale,
                     segments=20, rings=10)
        obj.parent = root
        obj.location = loc
        return obj

    def ltorus(name, loc, major, minor, mat, rot=(0.0, 0.0, 0.0)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=float(major), minor_radius=float(minor),
            major_segments=28, minor_segments=6, location=(0.0, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = name
        obj.data.materials.append(mat)
        obj.parent = root
        obj.location = loc
        obj.rotation_euler = rot
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def lrod(name, p1, p2, radius, mat, vertices=16):
        a, b = Vector(p1), Vector(p2)
        d = b - a
        length = d.length
        if length <= 1e-6:
            return None
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=int(vertices), radius=float(radius),
            depth=float(length), location=(0.0, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = name
        obj.data.materials.append(mat)
        obj.parent = root
        obj.location = (a + b) / 2.0
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = d.to_track_quat("Z", "Y")
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def lbeam(name, p1, p2, width, height, mat, bevel=0.004):
        a, b = Vector(p1), Vector(p2)
        d = b - a
        length = d.length
        if length <= 1e-6:
            return None
        obj = cube(name, (0.0, 0.0, 0.0), (float(width), float(height),
                                           float(length)), mat, bevel=bevel)
        obj.parent = root
        obj.location = (a + b) / 2.0
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = d.to_track_quat("Z", "Y")
        return obj

    def lpin(name, center, axis, radius, depth, mat, vertices=24):
        axis = Vector(axis).normalized()
        c = Vector(center)
        return lrod(name, c - axis * float(depth) / 2.0,
                    c + axis * float(depth) / 2.0, radius, mat,
                    vertices=vertices)

    def bolt(name, loc, size=0.008, depth=0.008, axis="Z", mat=None):
        mat = mat or mats["eng_steel"]
        c = Vector(loc)
        if axis == "Z":
            return lcyl(name, tuple(c), size, depth, mat, vertices=6)
        if axis == "Y":
            return lcyl(name, tuple(c), size, depth, mat,
                        rot=(math.radians(90), 0.0, 0.0), vertices=6)
        return lcyl(name, tuple(c), size, depth, mat,
                    rot=(0.0, math.radians(90), 0.0), vertices=6)

    # --- lower aluminium base plate, standoffs and two body modules ------
    lcube("Bot_Chassis_Base", (0.0, -0.020, 0.235),
          (0.340, 0.500, 0.018), mats["eng_alu"], bevel=0.022)
    for j, x in enumerate((-0.130, 0.130)):
        for k, y in enumerate((0.080, -0.140)):
            lcyl("Bot_Standoff_%d_%d" % (j, k), (x, y, 0.266),
                 0.011, 0.045, mats["eng_steel"], vertices=12)
    # front sensor module = cephalothorax
    lcube("Bot_Cephalothorax", (0.0, 0.130, 0.305),
          (0.280, 0.180, 0.105), mats["eng_armor"], bevel=0.012)
    lcube("Bot_Front_Cover", (0.0, 0.128, 0.365),
          (0.252, 0.152, 0.018), mats["eng_alu"], bevel=0.010)
    for j, x in enumerate((-0.095, 0.095)):
        for k, y in enumerate((0.072, 0.186)):
            bolt("Bot_FrontBolt_%d_%d" % (j, k), (x, y, 0.377))
    # rear battery / compute module = abdomen
    lcube("Bot_Abdomen", (0.0, -0.170, 0.315),
          (0.270, 0.260, 0.135), mats["eng_armor"], bevel=0.016)
    lcube("Bot_Battery_Hatch", (0.0, -0.170, 0.389),
          (0.225, 0.205, 0.016), mats["eng_alu"], bevel=0.010)
    for j, x in enumerate((-0.088, 0.088)):
        for k, y in enumerate((0.088, -0.088)):
            yy = -0.170 + y
            bolt("Bot_RearBolt_%d_%d" % (j, k), (x, yy, 0.401), size=0.009)
    for k in range(4):
        lcube("Bot_HatchSlot_%d" % k, (-0.015, -0.225 - k * 0.022, 0.398),
              (0.085, 0.010, 0.004), mats["eng_dark"], bevel=0.002)
    # high-current connector on rear face (orange accent)
    lcube("Bot_RearConnector", (0.075, -0.304, 0.322),
          (0.036, 0.014, 0.020), mats["eng_orange"], bevel=0.004)
    # central waist spine and yaw bearing between the two modules
    lcube("Bot_Spine", (0.0, 0.003, 0.310), (0.155, 0.060, 0.090),
          mats["eng_alu"], bevel=0.010)
    lcyl("Bot_Waist_Bearing", (0.0, 0.003, 0.285), 0.052, 0.030,
         mats["eng_steel"], vertices=28, bevel=0.004)
    bolt("Bot_Waist_Bolt", (0.0, 0.003, 0.371), size=0.012, depth=0.008,
         mat=mats["eng_brass"])
    # side chassis rails
    for side_name, sx in (("L", -1.0), ("R", 1.0)):
        lcube("Bot_SideRail_" + side_name, (sx * 0.157, -0.025, 0.350),
              (0.018, 0.390, 0.026), mats["eng_alu"], bevel=0.006)
        for k, yy in enumerate((0.120, 0.020, -0.080, -0.180)):
            bolt("Bot_RailBolt_%s_%d" % (side_name, k),
                 (sx * 0.166, yy, 0.350), size=0.007, depth=0.012,
                 axis="X")

    # --- front sensor pack: no human-like face, all mechanical ------------
    lcube("Bot_Sensor_Face", (0.0, 0.226, 0.326),
          (0.250, 0.022, 0.088), mats["eng_alu"], bevel=0.012)
    for side_name, sx in (("L", -1.0), ("R", 1.0)):
        # main stereo camera barrel, focus ring, glass and brass retainer
        lcyl("Bot_Camera_Housing_" + side_name, (sx * 0.062, 0.248, 0.347),
             0.038, 0.042, mats["eng_dark"],
             rot=(math.radians(90), 0.0, 0.0), vertices=28, bevel=0.005)
        lcyl("Bot_Camera_Barrel_" + side_name, (sx * 0.062, 0.274, 0.347),
             0.030, 0.014, mats["eng_alu"],
             rot=(math.radians(90), 0.0, 0.0), vertices=28, bevel=0.003)
        lcyl("Bot_Camera_Lens_" + side_name, (sx * 0.062, 0.283, 0.347),
             0.023, 0.008, mats["eng_glass"],
             rot=(math.radians(90), 0.0, 0.0), vertices=28)
        ltorus("Bot_Camera_Iris_" + side_name, (sx * 0.062, 0.286, 0.347),
               0.024, 0.003, mats["eng_brass"],
               rot=(math.radians(90), 0.0, 0.0))
        # two auxiliary time-of-flight sensors outboard
        lcyl("Bot_AuxSensor_" + side_name, (sx * 0.108, 0.242, 0.333),
             0.016, 0.026, mats["eng_steel"],
             rot=(math.radians(90), 0.0, 0.0), vertices=20)
        lcyl("Bot_AuxLens_" + side_name, (sx * 0.108, 0.259, 0.333),
             0.010, 0.008, mats["eng_glass"],
             rot=(math.radians(90), 0.0, 0.0), vertices=20)
        # microphone ports
        lcyl("Bot_Mic_" + side_name, (sx * 0.088, 0.241, 0.295),
             0.006, 0.012, mats["eng_dark"],
             rot=(math.radians(90), 0.0, 0.0), vertices=14)
        bolt("Bot_FaceBolt_" + side_name, (sx * 0.115, 0.238, 0.362),
             size=0.006, depth=0.006, axis="Y", mat=mats["eng_brass"])
    # circular speaker grille: concentric metal rings, no smiling mouth
    lcyl("Bot_Speaker", (0.0, 0.240, 0.296), 0.040, 0.014,
         mats["eng_rubber"], rot=(math.radians(90), 0.0, 0.0), vertices=28)
    for k, rr in enumerate((0.032, 0.022, 0.012)):
        ltorus("Bot_SpeakerRing_%d" % k, (0.0, 0.249, 0.296), rr, 0.0025,
               mats["eng_steel"], rot=(math.radians(90), 0.0, 0.0))
    # small amber status LED bar and green power LED on top front edge
    lcube("Bot_StatusLED", (0.0, 0.212, 0.370), (0.036, 0.008, 0.006),
          mats["eng_led"], bevel=0.002)
    lcyl("Bot_PowerLED", (0.098, 0.212, 0.370), 0.004, 0.005,
         mats["eng_green"], vertices=12)
    # two forward-facing indicator microphones / access fasteners
    bolt("Bot_FrontCenterBolt", (0.0, 0.238, 0.370), size=0.006,
         depth=0.008, axis="Y")

    # --- eight identical legs, four pairs ---------------------------------
    leg_plan = [
        ("F", 38.0, 0.170, 0.155),
        ("M1", 70.0, 0.060, 0.155),
        ("M2", 108.0, -0.050, 0.155),
        ("R", 142.0, -0.160, 0.155),
    ]
    for tag, az_deg, ay, ax in leg_plan:
        az = math.radians(az_deg)
        for side_name, side in (("L", -1.0), ("R", 1.0)):
            label = "%s_%s" % (tag, side_name)
            direction = Vector((side * math.sin(az), math.cos(az), 0.0))
            perp = Vector((-direction.y, direction.x, 0.0))
            # bolted hip bracket under the side rail
            lcube("Bot_HipBracket_" + label, (side * 0.166, ay, 0.300),
                  (0.062, 0.074, 0.052), mats["eng_alu"], bevel=0.008)
            bolt("Bot_BracketBoltA_" + label, (side * 0.190, ay - 0.022, 0.330))
            bolt("Bot_BracketBoltB_" + label, (side * 0.190, ay + 0.022, 0.330))
            p0 = Vector((side * 0.178, ay, 0.300))
            p1 = p0 + direction * 0.060
            p2 = p1 + direction * 0.175 + Vector((0.0, 0.0, 0.135))
            p3 = p2 + direction * 0.135 + Vector((0.0, 0.0, -0.305))
            p4 = p3 + direction * 0.095 + Vector((0.0, 0.0, -0.110))
            p4.z = 0.020
            # hip yaw joint (vertical axis)
            lcyl("Bot_Hip_" + label, tuple(p0), 0.040, 0.070,
                 mats["eng_steel"], vertices=24, bevel=0.005)
            lcyl("Bot_HipCap_" + label, (p0.x, p0.y, 0.342), 0.026, 0.014,
                 mats["eng_brass"], vertices=20)
            # coxa link + shoulder pitch pin
            lbeam("Bot_Coxa_" + label,
                  Vector((p0.x, p0.y, 0.302)), Vector((p1.x, p1.y, 0.302)),
                  0.048, 0.036, mats["eng_alu"], bevel=0.006)
            lpin("Bot_Shoulder_" + label, tuple(p1), tuple(perp), 0.034,
                 0.086, mats["eng_steel"])
            lrod("Bot_ShoulderCap_" + label,
                 p1 + perp * 0.043, p1 + perp * 0.058, 0.020,
                 mats["eng_brass"], vertices=20)
            # femur box beam with a parallel linear actuator above it
            lbeam("Bot_Femur_" + label, tuple(p1), tuple(p2),
                  0.036, 0.046, mats["eng_armor"], bevel=0.005)
            lbeam("Bot_FemurWeb_" + label,
                  p1.lerp(p2, 0.24), p1.lerp(p2, 0.74),
                  0.038, 0.022, mats["eng_dark"], bevel=0.002)
            s1 = p1 + Vector((0.0, 0.0, 0.058))
            s2 = p1.lerp(p2, 0.83) + Vector((0.0, 0.0, 0.046))
            sm = s1.lerp(s2, 0.55)
            lrod("Bot_ActuatorBarrel_" + label, s1, sm, 0.016,
                 mats["eng_dark"], vertices=18)
            lrod("Bot_ActuatorRod_" + label, sm, s2, 0.0075,
                 mats["eng_steel"], vertices=14)
            lcyl("Bot_ActuatorCap_" + label, (s1.x, s1.y, s1.z), 0.020,
                 0.012, mats["eng_brass"], vertices=18)
            lcyl("Bot_ActuatorEnd_" + label, (s2.x, s2.y, s2.z), 0.014,
                 0.012, mats["eng_steel"], vertices=16)
            # knee pin with outer brass cap, tibia box beam
            lpin("Bot_Knee_" + label, tuple(p2), tuple(perp), 0.032,
                 0.090, mats["eng_steel"])
            lrod("Bot_KneeCap_" + label,
                 p2 + perp * 0.045, p2 + perp * 0.062, 0.022,
                 mats["eng_brass"], vertices=20)
            lbeam("Bot_Tibia_" + label, tuple(p2), tuple(p3),
                  0.026, 0.032, mats["eng_alu"], bevel=0.004)
            # tibia secondary link / passive flexion strut
            t1 = p2.lerp(p3, 0.12) + Vector((0.0, 0.0, -0.032))
            t2 = p2.lerp(p3, 0.62) + Vector((0.0, 0.0, -0.032))
            lrod("Bot_TibiaLink_" + label, t1, t2, 0.007,
                 mats["eng_brass"], vertices=12)
            # ankle pin, tarsus link and TPU foot pad
            lpin("Bot_Ankle_" + label, tuple(p3), tuple(perp), 0.024,
                 0.064, mats["eng_brass"])
            lbeam("Bot_Tarsus_" + label, tuple(p3), tuple(p4),
                  0.018, 0.024, mats["eng_dark"], bevel=0.003)
            lcyl("Bot_FootPad_" + label, (p4.x, p4.y, 0.012), 0.032, 0.016,
                 mats["eng_rubber"], vertices=28, bevel=0.004)
            bolt("Bot_FootBolt_" + label, (p4.x, p4.y, 0.021),
                 size=0.007, depth=0.006, mat=mats["eng_brass"])
    return root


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
    odata.angle = math.radians(82.0)
    odata.clip_start = 0.05
    odata.clip_end = 50.0
    over = bpy.data.objects.new("Camera_Overview", odata)
    bpy.context.collection.objects.link(over)
    over.location = (0.72, 5.03, 2.74)
    target = Vector((3.05, 2.40, 0.72))
    over.rotation_euler = (target - over.location).to_track_quat(
        "-Z", "Y").to_euler()

    # reverse three-quarter view: door, left-wall art, plant, lamp, shelf
    rdata = bpy.data.cameras.new("Camera_Reverse")
    rdata.sensor_fit = "HORIZONTAL"
    rdata.angle = math.radians(74.0)
    rdata.clip_start = 0.05
    rdata.clip_end = 50.0
    reverse = bpy.data.objects.new("Camera_Reverse", rdata)
    bpy.context.collection.objects.link(reverse)
    reverse.location = (5.05, 0.85, 2.42)
    rtarget = Vector((2.35, 3.75, 1.00))
    reverse.rotation_euler = (rtarget - reverse.location).to_track_quat(
        "-Z", "Y").to_euler()

    # right-wall three-quarter view: shelf, books, right-wall print, door,
    # phone table and caregiver
    wdata = bpy.data.cameras.new("Camera_Right")
    wdata.sensor_fit = "HORIZONTAL"
    wdata.angle = math.radians(78.0)
    wdata.clip_start = 0.05
    wdata.clip_end = 50.0
    right = bpy.data.objects.new("Camera_Right", wdata)
    bpy.context.collection.objects.link(right)
    right.location = (1.25, 0.70, 2.35)
    wtarget = Vector((3.55, 3.75, 1.02))
    right.rotation_euler = (wtarget - right.location).to_track_quat(
        "-Z", "Y").to_euler()

    # close portrait of the spider-like learner body
    bdata = bpy.data.cameras.new("Camera_Bot")
    bdata.sensor_fit = "HORIZONTAL"
    bdata.angle = math.radians(48.0)
    bdata.clip_start = 0.03
    bdata.clip_end = 50.0
    botcam = bpy.data.objects.new("Camera_Bot", bdata)
    bpy.context.collection.objects.link(botcam)
    botcam.location = (3.85, 2.70, 0.98)
    btarget = Vector((3.0, 4.05, 0.30))
    botcam.rotation_euler = (btarget - botcam.location).to_track_quat(
        "-Z", "Y").to_euler()

    scene.camera = cam
    return cam, over, reverse, right, botcam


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


def render_previews(preview_dir, cam_agent, cam_over, cam_reverse, cam_right,
                    cam_bot):
    scene = bpy.context.scene
    setup_render()
    os.makedirs(preview_dir, exist_ok=True)
    for cam, name, res in (
            (cam_agent, "agent_view.png", (800, 600)),
            (cam_over, "overview.png", (900, 650)),
            (cam_reverse, "reverse_view.png", (900, 650)),
            (cam_right, "right_wall.png", (900, 650)),
            (cam_bot, "bot_spider.png", (900, 650))):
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
        "mouth": make_material("Mouth", (132, 82, 78), 0.65),
        "collar": make_material("Collar", (205, 202, 192), 0.75),
        "floor_line": make_material("Floor_Seam", (40, 33, 27), 0.65),
        "wainscot": make_material("Wainscot", (72, 58, 46), 0.62),
        "wainscot_trim": make_material("Wainscot_Trim", (88, 70, 54), 0.52),
        "molding": make_material("Crown_Molding", (160, 152, 138), 0.55),
        "rug_border": make_material("Rug_Border", (46, 54, 68), 0.95),
        "rug_accent": make_material("Rug_Accent", (86, 94, 110), 0.95),
        "frame_wood": make_material("Frame_Wood", (54, 39, 28), 0.45),
        "art_cream": make_material("Art_Cream", (200, 184, 155), 0.85),
        "art_teal": make_material("Art_Teal", (72, 112, 110), 0.8),
        "art_rust": make_material("Art_Rust", (156, 84, 62), 0.8),
        "art_navy": make_material("Art_Navy", (50, 66, 94), 0.8),
        "art_ochre": make_material("Art_Ochre", (196, 154, 82), 0.8),
        "plant_green": make_material("Plant_Green", (64, 118, 68), 0.62),
        "plant_dark": make_material("Plant_Dark", (40, 78, 48), 0.68),
        "terracotta": make_material("Terracotta", (150, 92, 62), 0.7),
        "ceramic": make_material("Ceramic", (188, 184, 172), 0.28),
        "soil": make_material("Soil", (42, 32, 25), 0.95),
        "book_rust": make_material("Book_Rust", (122, 62, 52), 0.72),
        "book_teal": make_material("Book_Teal", (58, 96, 98), 0.72),
        "book_navy": make_material("Book_Navy", (46, 58, 86), 0.72),
        "book_ochre": make_material("Book_Ochre", (164, 124, 62), 0.72),
        "pages": make_material("Book_Pages", (206, 196, 174), 0.85),
        "door_wood": make_material("Door_Wood", (64, 48, 36), 0.52),
        "door_trim": make_material("Door_Trim", (138, 128, 112), 0.55),
        "lamp_shade": make_material("Lamp_Shade", (255, 228, 186), 0.75,
                                    emission_rgb=(255, 205, 145),
                                    emission_strength=1.5),
        "bot_shell": make_material("Bot_Shell", (42, 44, 48), 0.42,
                                   metallic=0.35),
        "bot_panel": make_material("Bot_Panel", (66, 60, 54), 0.55,
                                   metallic=0.25),
        "bot_metal": make_material("Bot_Bronze_Joint", (150, 124, 82), 0.32,
                                   metallic=0.85),
        "bot_joint": make_material("Bot_Joint_Steel", (80, 84, 90), 0.28,
                                   metallic=0.8),
        "bot_lens": make_material("Bot_Lens_Glass", (10, 24, 42), 0.08,
                                  metallic=0.6),
        "bot_glow": make_material("Bot_Amber_Glow", (255, 178, 82), 0.35,
                                  emission_rgb=(255, 178, 82),
                                  emission_strength=1.9),
        "bot_pad": make_material("Bot_Rubber_Pad", (204, 194, 174), 0.82),
        "bot_cable": make_material("Bot_Black_Rubber", (20, 20, 22), 0.85),
        "bot_speaker": make_material("Bot_Speaker_Mesh", (24, 24, 26), 0.6,
                                     metallic=0.3),
        # engineering revision materials
        "eng_armor": make_material("Eng_Armor", (40, 43, 47), 0.48,
                                   metallic=0.5),
        "eng_alu": make_material("Eng_Aluminium", (112, 117, 122), 0.32,
                                 metallic=0.78),
        "eng_dark": make_material("Eng_Dark_Anodized", (27, 29, 32), 0.35,
                                  metallic=0.65),
        "eng_steel": make_material("Eng_Steel", (158, 163, 168), 0.22,
                                   metallic=0.9),
        "eng_brass": make_material("Eng_Brass", (166, 124, 70), 0.3,
                                   metallic=0.85),
        "eng_rubber": make_material("Eng_TPU_Rubber", (28, 28, 30), 0.88),
        "eng_glass": make_material("Eng_Lens_Glass", (9, 21, 34), 0.07,
                                   metallic=0.55),
        "eng_orange": make_material("Eng_HV_Orange", (220, 112, 44), 0.45),
        "eng_led": make_material("Eng_Status_Amber", (255, 178, 82), 0.35,
                                 emission_rgb=(255, 178, 82),
                                 emission_strength=1.8),
        "eng_green": make_material("Eng_Status_Green", (80, 210, 120), 0.35,
                                   emission_rgb=(80, 210, 120),
                                   emission_strength=1.5),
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
    add_decor(mats)
    add_spider_bot(mats)
    cam_agent, cam_over, cam_reverse, cam_right, cam_bot = \
        add_lights_and_camera()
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
    render_previews(preview_dir, cam_agent, cam_over, cam_reverse, cam_right,
                    cam_bot)


if __name__ == "__main__":
    main()
