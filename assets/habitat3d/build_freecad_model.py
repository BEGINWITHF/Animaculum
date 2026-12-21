"""Build the rev-A engineering model of the 8-legged learner in FreeCAD.

Run from the repository root with the FreeCADCmd installed in the user
profile (FreeCAD 1.1.4; direct macro arguments are not picked up by this
build, so use -c exec):
    freecadcmd -c "exec(open('assets/habitat3d/build_freecad_model.py').read())"

Coordinates are millimetres, Z up, local +Y forward.  The root pose is not
baked into the parts (assembly is around origin); the Blender room puts it
at (3.0, 4.05) m facing -Y.  Every part is a separate solid in a named
group, so this is an assembly-style concept model, not a fused blob.

Output:
    assets/habitat3d/freecad/habitat3d_spider.FCStd
    assets/habitat3d/freecad/habitat3d_spider.step
"""
import math
import os

import FreeCAD as App
import Part

HERE = (os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals()
        else os.path.abspath("assets/habitat3d"))
OUT_DIR = os.path.join(HERE, "freecad")
FCSTD = os.path.join(OUT_DIR, "habitat3d_spider.FCStd")
STEP = os.path.join(OUT_DIR, "habitat3d_spider.step")

COLORS = {
    "armor": (0.157, 0.169, 0.184),
    "alu": (0.439, 0.459, 0.478),
    "dark": (0.106, 0.114, 0.125),
    "steel": (0.620, 0.639, 0.659),
    "brass": (0.651, 0.486, 0.275),
    "rubber": (0.110, 0.110, 0.118),
    "glass": (0.035, 0.082, 0.133),
    "orange": (0.863, 0.439, 0.173),
    "amber": (1.0, 0.698, 0.322),
    "green": (0.314, 0.824, 0.471),
}

LEG_PLAN = [
    ("F", 38.0, 170.0),
    ("M1", 70.0, 60.0),
    ("M2", 108.0, -50.0),
    ("R", 142.0, -160.0),
]

doc = App.newDocument("ANB_Habitat3D_Spider")
doc.Label = "A_Nice_Bot Habitat 3D - 8-leg Spider rev A"
groups = {}


def group(name, parent=None):
    if name in groups:
        return groups[name]
    g = doc.addObject("App::DocumentObjectGroup", name)
    try:
        if g.ViewObject is not None:
            g.ViewObject.Visibility = True
    except Exception:
        pass
    groups[name] = g
    if parent is not None:
        groups[parent].addObject(g)
    return g


def add_shape(name, shape, mat, grp):
    obj = doc.addObject("Part::Feature", name)
    obj.Label = name
    obj.Shape = shape
    grp.addObject(obj)
    try:
        if obj.ViewObject is not None:
            obj.ViewObject.ShapeColor = COLORS[mat]
            obj.ViewObject.LineColor = (0.05, 0.05, 0.06)
            obj.ViewObject.DisplayMode = "Flat Lines"
            obj.ViewObject.Visibility = True
    except Exception:
        pass
    return obj


def rot_z_to(direction):
    d = App.Vector(*direction)
    if d.Length < 1e-9:
        d = App.Vector(0.0, 0.0, 1.0)
    return App.Rotation(App.Vector(0.0, 0.0, 1.0), d)


AXIS = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0),
        "Z": (0.0, 0.0, 1.0)}


def box(name, center, dims, mat, grp):
    dx, dy, dz = dims
    s = Part.makeBox(dx, dy, dz, App.Vector(-dx / 2.0, -dy / 2.0, -dz / 2.0))
    obj = add_shape(name, s, mat, grp)
    obj.Placement = App.Placement(App.Vector(*center), App.Rotation())
    return obj


def cyl(name, center, radius, depth, mat, grp, axis="Z"):
    d = App.Vector(*AXIS[axis]) if isinstance(axis, str) else App.Vector(*axis)
    s = Part.makeCylinder(radius, depth, App.Vector(0, 0, -depth / 2.0),
                          App.Vector(0, 0, 1))
    obj = add_shape(name, s, mat, grp)
    obj.Placement = App.Placement(App.Vector(*center), rot_z_to(d))
    return obj


def rod(name, p1, p2, radius, mat, grp):
    a, b = App.Vector(*p1), App.Vector(*p2)
    d = b - a
    length = d.Length
    if length <= 1e-6:
        return None
    s = Part.makeCylinder(radius, length, a, d)
    return add_shape(name, s, mat, grp)


def beam(name, p1, p2, width, height, mat, grp):
    a, b = App.Vector(*p1), App.Vector(*p2)
    d = b - a
    length = d.Length
    if length <= 1e-6:
        return None
    s = Part.makeBox(width, height, length,
                     App.Vector(-width / 2.0, -height / 2.0, -length / 2.0))
    obj = add_shape(name, s, mat, grp)
    obj.Placement = App.Placement((a + b) * 0.5, rot_z_to(d))
    return obj


def torus(name, center, major, minor, mat, grp, axis="Y"):
    s = Part.makeTorus(major, minor)
    obj = add_shape(name, s, mat, grp)
    d = App.Vector(*AXIS[axis]) if isinstance(axis, str) else App.Vector(*axis)
    obj.Placement = App.Placement(App.Vector(*center), rot_z_to(d))
    return obj


def hexbolt(name, center, radius, depth, mat, grp, axis="Z"):
    pts = [App.Vector(radius * math.cos(math.radians(60 * k)),
                      radius * math.sin(math.radians(60 * k)), -depth / 2.0)
           for k in range(6)]
    pts.append(pts[0])
    face = Part.Face(Part.makePolygon(pts))
    s = face.extrude(App.Vector(0, 0, depth))
    obj = add_shape(name, s, mat, grp)
    d = AXIS[axis] if isinstance(axis, str) else axis
    obj.Placement = App.Placement(App.Vector(*center), rot_z_to(d))
    return obj


def mix(a, b, t):
    return App.Vector(a.x + (b.x - a.x) * t,
                      a.y + (b.y - a.y) * t,
                      a.z + (b.z - a.z) * t)


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in ("Chassis", "Sensors", "Legs"):
        group(name)
    chassis = groups["Chassis"]
    sensors = groups["Sensors"]
    legs_root = groups["Legs"]

    # ---------------- chassis plate + modules -------------------------
    box("Chassis_Base", (0, -20, 235), (340, 500, 18), "alu", chassis)
    for j, x in enumerate((-130, 130)):
        for k, y in enumerate((80, -140)):
            cyl("Standoff_%d_%d" % (j, k), (x, y, 266), 11, 45, "steel",
                chassis)
    box("Cephalothorax", (0, 130, 305), (280, 180, 105), "armor", chassis)
    box("Front_Cover", (0, 128, 365), (252, 152, 18), "alu", chassis)
    for j, x in enumerate((-95, 95)):
        for k, y in enumerate((72, 186)):
            hexbolt("FrontBolt_%d_%d" % (j, k), (x, y, 377), 7, 7, "steel",
                    chassis)
    box("Abdomen", (0, -170, 315), (270, 260, 135), "armor", chassis)
    box("Battery_Hatch", (0, -170, 389), (225, 205, 16), "alu", chassis)
    for j, x in enumerate((-88, 88)):
        for k, y in enumerate((88, -88)):
            hexbolt("RearBolt_%d_%d" % (j, k), (x, -170 + y, 401), 8, 8,
                    "steel", chassis)
    for k in range(4):
        box("HatchSlot_%d" % k, (-15, -225 - k * 22, 398),
            (85, 10, 4), "dark", chassis)
    box("RearConnector", (75, -304, 322), (36, 14, 20), "orange", chassis)
    box("Spine", (0, 3, 310), (155, 60, 90), "alu", chassis)
    cyl("WaistBearing", (0, 3, 285), 52, 30, "steel", chassis)
    hexbolt("WaistBolt", (0, 3, 371), 12, 8, "brass", chassis)
    for side, sx in (("L", -1.0), ("R", 1.0)):
        box("SideRail_" + side, (sx * 157, -25, 350), (18, 390, 26), "alu",
            chassis)
        for k, yy in enumerate((120, 20, -80, -180)):
            hexbolt("RailBolt_%s_%d" % (side, k), (sx * 166, yy, 350),
                    7, 12, "steel", chassis, axis="X")

    # ---------------- sensor face ------------------------------------
    box("Sensor_Face", (0, 226, 326), (250, 22, 88), "alu", sensors)
    for side, sx in (("L", -1.0), ("R", 1.0)):
        cyl("Camera_Housing_" + side, (sx * 62, 248, 347), 38, 42, "dark",
            sensors, axis="Y")
        cyl("Camera_Barrel_" + side, (sx * 62, 274, 347), 30, 14, "alu",
            sensors, axis="Y")
        cyl("Camera_Lens_" + side, (sx * 62, 283, 347), 23, 8, "glass",
            sensors, axis="Y")
        torus("Camera_Iris_" + side, (sx * 62, 286, 347), 24, 3, "brass",
              sensors, axis="Y")
        cyl("AuxSensor_" + side, (sx * 108, 242, 333), 16, 26, "steel",
            sensors, axis="Y")
        cyl("AuxLens_" + side, (sx * 108, 259, 333), 10, 8, "glass",
            sensors, axis="Y")
        cyl("Mic_" + side, (sx * 88, 241, 295), 6, 12, "dark", sensors,
            axis="Y")
        hexbolt("FaceBolt_" + side, (sx * 115, 238, 362), 6, 6, "brass",
                sensors, axis="Y")
    cyl("Speaker", (0, 240, 296), 40, 14, "rubber", sensors, axis="Y")
    for k, rr in enumerate((32, 22, 12)):
        torus("SpeakerRing_%d" % k, (0, 249, 296), rr, 2.5, "steel",
              sensors, axis="Y")
    box("StatusLED", (0, 212, 370), (36, 8, 6), "amber", sensors)
    cyl("PowerLED", (98, 212, 370), 4, 5, "green", sensors)
    hexbolt("FrontCenterBolt", (0, 238, 370), 6, 8, "steel", sensors,
            axis="Y")

    # ---------------- eight legs -------------------------------------
    for tag, az_deg, ay in LEG_PLAN:
        az = math.radians(az_deg)
        for side, sx in (("L", -1.0), ("R", 1.0)):
            label = "%s_%s" % (tag, side)
            lg = group("Leg_" + label, parent="Legs")
            dx, dy = sx * math.sin(az), math.cos(az)
            perp = (-dy, dx, 0.0)
            p0 = (sx * 178.0, ay, 300.0)
            p1 = (p0[0] + dx * 60.0, p0[1] + dy * 60.0, 300.0)
            p2 = (p1[0] + dx * 175.0, p1[1] + dy * 175.0, 435.0)
            p3 = (p2[0] + dx * 135.0, p2[1] + dy * 135.0, 130.0)
            p4 = (p3[0] + dx * 95.0, p3[1] + dy * 95.0, 20.0)
            box("HipBracket_" + label, (sx * 166, ay, 300),
                (62, 74, 52), "alu", lg)
            hexbolt("BracketBoltA_" + label,
                    (sx * 190, ay - 22, 330), 7, 7, "steel", lg)
            hexbolt("BracketBoltB_" + label,
                    (sx * 190, ay + 22, 330), 7, 7, "steel", lg)
            cyl("Hip_" + label, p0, 40, 70, "steel", lg)
            cyl("HipCap_" + label, (p0[0], p0[1], 342), 26, 14, "brass", lg)
            beam("Coxa_" + label, (p0[0], p0[1], 302),
                 (p1[0], p1[1], 302), 48, 36, "alu", lg)
            rod("Shoulder_" + label,
                tuple(App.Vector(*p1) - App.Vector(*perp) * 43.0),
                tuple(App.Vector(*p1) + App.Vector(*perp) * 43.0),
                34, "steel", lg)
            a = App.Vector(*p1) + App.Vector(*perp) * 43.0
            b = App.Vector(*p1) + App.Vector(*perp) * 58.0
            rod("ShoulderCap_" + label, tuple(a), tuple(b), 20, "brass", lg)
            beam("Femur_" + label, p1, p2, 36, 46, "armor", lg)
            q1 = mix(App.Vector(*p1), App.Vector(*p2), 0.24)
            q2 = mix(App.Vector(*p1), App.Vector(*p2), 0.74)
            beam("FemurWeb_" + label, tuple(q1), tuple(q2), 38, 22,
                 "dark", lg)
            s1 = App.Vector(*p1) + App.Vector(0, 0, 58)
            s2 = mix(App.Vector(*p1), App.Vector(*p2), 0.83) + \
                App.Vector(0, 0, 46)
            sm = mix(s1, s2, 0.55)
            rod("ActuatorBarrel_" + label, tuple(s1), tuple(sm), 16, "dark",
                lg)
            rod("ActuatorRod_" + label, tuple(sm), tuple(s2), 7.5, "steel",
                lg)
            cyl("ActuatorCap_" + label, tuple(s1), 20, 12, "brass", lg)
            cyl("ActuatorEnd_" + label, tuple(s2), 14, 12, "steel", lg)
            a = App.Vector(*p2) - App.Vector(*perp) * 45.0
            b = App.Vector(*p2) + App.Vector(*perp) * 45.0
            rod("Knee_" + label, tuple(a), tuple(b), 32, "steel", lg)
            a = App.Vector(*p2) + App.Vector(*perp) * 45.0
            b = App.Vector(*p2) + App.Vector(*perp) * 62.0
            rod("KneeCap_" + label, tuple(a), tuple(b), 22, "brass", lg)
            beam("Tibia_" + label, p2, p3, 26, 32, "alu", lg)
            t1 = mix(App.Vector(*p2), App.Vector(*p3), 0.12) + \
                App.Vector(0, 0, -32)
            t2 = mix(App.Vector(*p2), App.Vector(*p3), 0.62) + \
                App.Vector(0, 0, -32)
            rod("TibiaLink_" + label, tuple(t1), tuple(t2), 7, "brass", lg)
            a = App.Vector(*p3) - App.Vector(*perp) * 32.0
            b = App.Vector(*p3) + App.Vector(*perp) * 32.0
            rod("Ankle_" + label, tuple(a), tuple(b), 24, "brass", lg)
            beam("Tarsus_" + label, p3, p4, 18, 24, "dark", lg)
            cyl("FootPad_" + label, (p4[0], p4[1], 12), 32, 16, "rubber", lg)
            hexbolt("FootBolt_" + label, (p4[0], p4[1], 21), 7, 6, "brass",
                    lg)

    doc.recompute()
    objs = [o for o in doc.Objects if o.TypeId == "Part::Feature"]
    compound = Part.makeCompound([o.Shape for o in objs])
    bb = compound.BoundBox
    print("PARTS", len(objs))
    print("BBOX mm X %.1f..%.1f (%.1f) Y %.1f..%.1f (%.1f) "
          "Z %.1f..%.1f (%.1f)" % (
              bb.XMin, bb.XMax, bb.XLength, bb.YMin, bb.YMax, bb.YLength,
              bb.ZMin, bb.ZMax, bb.ZLength))
    print("VOLUME mm3 %.0f" % compound.Volume)
    doc.saveAs(FCSTD)
    try:
        Part.export(objs, STEP)
    except Exception as exc:
        print("Part.export failed:", exc)
        import Import
        Import.export(objs, STEP)
    print("WROTE", FCSTD, STEP)


def _ensure_gui_visibility():
    """GUI save only: make every group/part visible and persist GuiDocument."""
    if not getattr(App, "GuiUp", False):
        return
    doc = App.ActiveDocument
    for obj in doc.Objects:
        vo = getattr(obj, "ViewObject", None)
        if vo is not None:
            vo.Visibility = True
    doc.save()


if __name__ == "__main__":
    build()
    _ensure_gui_visibility()
