"""Generate the concept engineering drawing for the 8-legged learner.

The numeric model matches assets/habitat3d/build_scene.py `add_spider_bot`
(rev A engineering version). Units in the drawing are millimetres.
Output: assets/habitat3d/drawings/engineering_drawing.png (and .pdf).
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "drawings")

FONT_REG = "/nix/store/kp5lps9p6rz35cqqgjxm39qgb0bfdzf7-liberation-fonts-2.1.5/share/fonts/truetype/LiberationSans-Regular.ttf"
FONT_BOLD = "/nix/store/kp5lps9p6rz35cqqgjxm39qgb0bfdzf7-liberation-fonts-2.1.5/share/fonts/truetype/LiberationSans-Bold.ttf"
FONT_MONO = "/nix/store/nq6mpmxaqgkr374a3sxhlf1h9jsy2rgh-dejavu-fonts-2.37/share/fonts/truetype/DejaVuSansMono.ttf"

W, H = 2400, 1700
INK = (22, 32, 44)
BLUE = (28, 92, 158)
RED = (172, 40, 40)
GREY = (116, 124, 132)
FILL = (220, 226, 232)
FILL2 = (194, 202, 210)
GREEN = (42, 112, 84)
PAPER = (248, 247, 243)
GRID = (228, 230, 231)


def font(size, bold=False, mono=False):
    return ImageFont.truetype(
        FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG), size)


def text(draw, xy, s, size=18, color=INK, bold=False, anchor="la",
         mono=False):
    draw.text(xy, s, font=font(size, bold, mono), fill=color, anchor=anchor)


def arrow(draw, tip, direction, size=11, color=BLUE, width=2):
    dx, dy = direction
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    px, py = -dy, dx
    x, y = tip
    a = (x - dx * size + px * size * 0.36,
         y - dy * size + py * size * 0.36)
    b = (x - dx * size - px * size * 0.36,
         y - dy * size - py * size * 0.36)
    draw.polygon([tip, a, b], fill=color)


def dim_h(draw, x1, x2, y, label, ext_y=None, color=BLUE, size=16):
    """Horizontal dimension between x1..x2 at y (paper px)."""
    if ext_y is not None:
        for x in (x1, x2):
            draw.line([(x, ext_y), (x, y + (8 if y > ext_y else -8))],
                      fill=color, width=1)
    draw.line([(x1, y), (x2, y)], fill=color, width=2)
    arrow(draw, (x1, y), (-1, 0), color=color)
    arrow(draw, (x2, y), (1, 0), color=color)
    text(draw, ((x1 + x2) / 2, y - 4), label, size=size, color=color,
         anchor="mb", bold=True)


def dim_v(draw, y1, y2, x, label, ext_x=None, color=BLUE, size=16,
          label_y=None):
    if ext_x is not None:
        for y in (y1, y2):
            draw.line([(ext_x, y), (x + (8 if x > ext_x else -8), y)],
                      fill=color, width=1)
    draw.line([(x, y1), (x, y2)], fill=color, width=2)
    arrow(draw, (x, y1), (0, -1), color=color)
    arrow(draw, (x, y2), (0, 1), color=color)
    ty = (y1 + y2) / 2 if label_y is None else label_y
    text(draw, (x - 6, ty), label, size=size, color=color,
         anchor="rm", bold=True)


def dashed(draw, p1, p2, color=RED, width=1, dash=10, gap=6):
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    t = 0.0
    while t < length:
        a = (x1 + ux * t, y1 + uy * t)
        b = (x1 + ux * min(length, t + dash), y1 + uy * min(length, t + dash))
        draw.line([a, b], fill=color, width=width)
        t += dash + gap


def center_cross(draw, x, y, r=12, color=RED):
    dashed(draw, (x - r, y), (x + r, y), color=color)
    dashed(draw, (x, y - r), (x, y + r), color=color)


def leader(draw, start, elbow, label, color=INK, size=16, bold=False,
           align="left"):
    draw.line([start, elbow], fill=color, width=1)
    ex, ey = elbow
    tail = (ex + (30 if align == "left" else -30), ey)
    draw.line([elbow, tail], fill=color, width=1)
    draw.ellipse([start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4],
                 fill=color)
    text(draw, (tail[0] + (4 if align == "left" else -4), tail[1]), label,
         size=size, color=color, bold=bold, anchor="lm")


# ---------------------------------------------------------------- geometry
LEG_PLAN = [
    ("F", 38.0, 170.0, 155.0),
    ("M1", 70.0, 60.0, 155.0),
    ("M2", 108.0, -50.0, 155.0),
    ("R", 142.0, -160.0, 155.0),
]


def leg_points_mm(az_deg, ay, ax):
    out = []
    for side in (-1.0, 1.0):
        az = math.radians(az_deg)
        dx = side * math.sin(az)
        dy = math.cos(az)
        p0 = (side * 178.0, ay, 300.0)
        p1 = (p0[0] + dx * 60.0, p0[1] + dy * 60.0, 300.0)
        p2 = (p1[0] + dx * 175.0, p1[1] + dy * 175.0, 435.0)
        p3 = (p2[0] + dx * 135.0, p2[1] + dy * 135.0, 130.0)
        p4 = (p3[0] + dx * 95.0, p3[1] + dy * 95.0, 20.0)
        out.append((side, [p0, p1, p2, p3, p4], (dx, dy)))
    return out


def _r(draw, x0, y0, x1, y1, **kw):
    draw.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], **kw)


def draw_top_view(draw, ox, oy, s):
    cx = ox + 420
    cy = oy + 330

    def P(x, y):
        return (cx + x * s, cy - y * s)

    for gx in range(-700, 701, 100):
        draw.line([P(gx, 650), P(gx, -650)], fill=GRID, width=1)
    for gy in range(-600, 701, 100):
        draw.line([P(-700, gy), P(700, gy)], fill=GRID, width=1)

    feet = []
    for tag, az, ay, ax in LEG_PLAN:
        for side, pts, (dx, dy) in leg_points_mm(az, ay, ax):
            p0, p1, p2, p3, p4 = pts
            feet.append(p4)
            wheel = [(p[0], p[1]) for p in pts]
            draw.line([P(*q) for q in wheel], fill=INK, width=10)
            draw.line([P(*q) for q in wheel], fill=FILL, width=5)
            bx, by = P(side * 166, ay)
            _r(draw, bx - 31 * s, by - 37 * s, bx + 31 * s, by + 37 * s,
               outline=INK, width=2, fill=FILL2)
            for q, r in ((p0, 40), (p1, 34), (p2, 32), (p3, 24)):
                px, py = P(q[0], q[1])
                draw.ellipse([px - r * s, py - r * s, px + r * s, py + r * s],
                             fill=FILL2, outline=INK, width=2)
                draw.ellipse([px - 7 * s, py - 7 * s, px + 7 * s, py + 7 * s],
                             fill=INK)
            fx, fy = P(p4[0], p4[1])
            rr = 32 * s
            draw.ellipse([fx - rr, fy - rr, fx + rr, fy + rr],
                         fill=(66, 66, 70), outline=INK, width=2)
            draw.ellipse([fx - 7 * s, fy - 7 * s, fx + 7 * s, fy + 7 * s],
                         outline=FILL, width=2)
            dashed(draw, P(0, 0), P(p4[0] * 0.88, p4[1] * 0.88), color=GREY,
                   width=1)
    # chassis base plate 340 x 500 mm
    _r(draw, *P(-170, 230), *P(170, -270), fill=FILL, outline=INK, width=3)
    for sx in (-157, 157):
        _r(draw, *P(sx - 9, 170), *P(sx + 9, -220), fill=FILL2, outline=INK,
           width=2)
    # front sensor module (y 40..220)
    _r(draw, *P(-140, 220), *P(140, 40), fill=(206, 214, 222), outline=INK,
       width=3)
    _r(draw, *P(-126, 204), *P(126, 52), fill=FILL, outline=INK, width=2)
    # sensor face bar (y 215..237)
    _r(draw, *P(-125, 237), *P(125, 215), fill=FILL2, outline=INK, width=2)
    for sx in (-62, 62):
        px, py = P(sx, 248)
        for rr, fillc in ((38, FILL2), (30, FILL2), (23, (50, 62, 76))):
            draw.ellipse([px - rr * s, py - rr * s, px + rr * s, py + rr * s],
                         fill=fillc, outline=INK,
                         width=2 if rr == 38 else 1)
    px, py = P(0, 240)
    for rr in (40, 32, 22, 12):
        draw.ellipse([px - rr * s, py - rr * s, px + rr * s, py + rr * s],
                     outline=INK, width=2 if rr == 40 else 1)
    # rear battery module (y -40..-300, hatch -272.5..-67.5)
    _r(draw, *P(-135, -40), *P(135, -300), fill=(206, 214, 222), outline=INK,
       width=3)
    _r(draw, *P(-112.5, -67.5), *P(112.5, -272.5), fill=FILL, outline=INK,
       width=2)
    for k in range(4):
        _r(draw, *P(-57.5, -225 - k * 22 + 5), *P(27.5, -225 - k * 22 - 5),
           fill=(88, 96, 104), outline=INK, width=1)
    for sx in (-88, 88):
        for sy in (-82, -258):
            px, py = P(sx, sy)
            draw.ellipse([px - 5 * s, py - 5 * s, px + 5 * s, py + 5 * s],
                         fill=INK)
    px, py = P(0, 3)
    rr = 52 * s
    draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=FILL2,
                 outline=INK, width=2)
    draw.ellipse([px - 16 * s, py - 16 * s, px + 16 * s, py + 16 * s],
                 outline=INK, width=2)
    dashed(draw, P(0, 600), P(0, -620), color=RED)
    dashed(draw, P(-680, 0), P(680, 0), color=RED)

    fx1 = min(p[0] for p in feet)
    fx2 = max(p[0] for p in feet)
    fy1 = min(p[1] for p in feet)
    dim_h(draw, P(fx1, 0)[0], P(fx2, 0)[0], oy + 690,
          "LEG SPAN %.0f" % (fx2 - fx1), ext_y=P(0, fy1)[1])
    dim_h(draw, P(-170, 0)[0], P(170, 0)[0], oy + 735, "BASE W 340",
          ext_y=P(0, -270)[1])
    dim_v(draw, P(0, 230)[1], P(0, -270)[1], ox + 650, "BASE L 500",
          ext_x=P(170, 0)[0], label_y=P(0, -255)[1])
    dim_v(draw, P(0, 289)[1], P(0, -311)[1], ox + 760, "BODY L 600",
          ext_x=P(140, 0)[0], label_y=P(0, 274)[1])
    leader(draw, P(-62, 286), (ox + 30, oy + 115),
           "STEREO CAMERA 2× (P=124)", size=13)
    leader(draw, P(-198, 70), (ox + 35, oy + 560),
           "HIP BRACKET + YAW 8×", size=13)
    leader(draw, P(0, -170), (ox + 690, oy + 555),
           "BATTERY / COMPUTE", size=13)
    leader(draw, P(470, 160), (ox + 680, oy + 110),
           "LEG ×8 (TYP.)", size=13)
    text(draw, (ox + 34, oy + 10), "TOP VIEW  (PLAN, FRONT ▲)", size=21,
         bold=True)


def draw_front_view(draw, ox, oy, s):
    cx = ox + 420
    floor_y = oy + 500

    def P(x, z):
        return (cx + x * s, floor_y - z * s)

    draw.line([(ox + 20, floor_y), (ox + 830, floor_y)], fill=GREY, width=3)
    text(draw, (ox + 815, floor_y + 8), "FLOOR z=0", size=12, color=GREY,
         anchor="ra")
    for tag, az, ay, ax in LEG_PLAN:
        for side, pts, (dx, dy) in leg_points_mm(az, ay, ax):
            proj = [(p[0], p[2]) for p in pts]
            w = 8 if side < 0 else 12
            draw.line([P(*q) for q in proj], fill=INK, width=w)
            draw.line([P(*q) for q in proj], fill=FILL, width=max(2, w - 5))
            for q in (pts[0], pts[1], pts[2], pts[3]):
                px, py = P(q[0], q[2])
                rr = 27 * s
                draw.ellipse([px - rr, py - rr, px + rr, py + rr],
                             fill=FILL2, outline=INK, width=2)
            px, py = P(pts[4][0], pts[4][2])
            _r(draw, px - 26 * s, py - 14 * s, px + 26 * s, py + 14 * s,
               fill=(66, 66, 70), outline=INK, width=2)
    _r(draw, *P(-170, 244), *P(170, 226), fill=FILL2, outline=INK, width=3)
    _r(draw, *P(-140, 358), *P(140, 253), fill=(206, 214, 222), outline=INK,
       width=3)
    _r(draw, *P(-126, 374), *P(126, 356), fill=FILL, outline=INK, width=2)
    _r(draw, *P(-125, 370), *P(125, 282), fill=FILL2, outline=INK, width=2)
    for sx in (-62, 62):
        px, py = P(sx, 347)
        for rr, fillc in ((38, FILL2), (30, FILL2), (23, (50, 62, 76))):
            draw.ellipse([px - rr * s, py - rr * s, px + rr * s, py + rr * s],
                         fill=fillc, outline=INK,
                         width=2 if rr == 38 else 1)
        px, py = P(sx * 1.74, 333)
        for rr in (16, 10):
            draw.ellipse([px - rr * s, py - rr * s, px + rr * s, py + rr * s],
                         fill=(50, 62, 76) if rr == 10 else FILL2, outline=INK,
                         width=1)
    px, py = P(0, 296)
    for rr in (40, 32, 22, 12):
        draw.ellipse([px - rr * s, py - rr * s, px + rr * s, py + rr * s],
                     fill=(92, 98, 104) if rr == 40 else None, outline=INK,
                     width=2 if rr == 40 else 1)
    dashed(draw, P(0, 520), P(0, 0), color=RED)
    dashed(draw, P(-620, 0), P(620, 0), color=RED)
    dim_v(draw, P(0, 300)[1], P(0, 0)[1], ox + 730, "HIP AXIS 300",
          ext_x=P(190, 0)[0], label_y=P(0, 112)[1])
    dim_v(draw, P(0, 467)[1], P(0, 0)[1], ox + 845, "OVERALL H 467",
          ext_x=P(140, 0)[0], label_y=P(0, 346)[1])
    dim_h(draw, P(-62, 0)[0], P(62, 0)[0], oy + 545, "CAMERA PITCH 124",
          ext_y=P(0, 300)[1])
    dim_h(draw, P(-615, 0)[0], P(615, 0)[0], oy + 585, "LEG SPAN 1230",
          ext_y=floor_y)
    leader(draw, P(-62, 347), (ox + 25, oy + 70), "CAMERA Ø76", size=13)
    leader(draw, P(0, 296), (ox + 700, oy + 70), "SPEAKER Ø80", size=13,
           align="right")
    leader(draw, P(-178, 300), (ox + 25, oy + 215),
           "HIP YAW ACTUATOR 8×", size=13)
    leader(draw, P(500, 435), (ox + 680, oy + 250), "PASSIVE KNEE",
           size=13, align="right")
    text(draw, (ox + 34, oy + 10), "FRONT VIEW  (SENSOR FACE, 3RD ANGLE)",
         size=21, bold=True)


def draw_side_view(draw, ox, oy, s):
    cx = ox + 300
    floor_y = oy + 500

    def P(y, z):
        return (cx + y * s, floor_y - z * s)

    draw.line([(ox + 10, floor_y), (ox + 645, floor_y)], fill=GREY, width=3)
    for tag, az, ay, ax in LEG_PLAN:
        for side, pts, (dx, dy) in leg_points_mm(az, ay, ax):
            proj = [(p[1], p[2]) for p in pts]
            w = 8 if side < 0 else 12
            draw.line([P(*q) for q in proj], fill=INK, width=w)
            draw.line([P(*q) for q in proj], fill=FILL, width=max(2, w - 5))
            for q in (pts[0], pts[1], pts[2], pts[3]):
                px, py = P(q[1], q[2])
                rr = 25 * s
                draw.ellipse([px - rr, py - rr, px + rr, py + rr],
                             fill=FILL2, outline=INK, width=2)
            px, py = P(pts[4][1], pts[4][2])
            _r(draw, px - 25 * s, py - 14 * s, px + 25 * s, py + 14 * s,
               fill=(66, 66, 70), outline=INK, width=2)
    _r(draw, *P(-270, 244), *P(230, 226), fill=FILL2, outline=INK, width=3)
    _r(draw, *P(220, 358), *P(40, 253), fill=(206, 214, 222), outline=INK,
       width=3)
    _r(draw, *P(204, 374), *P(52, 356), fill=FILL, outline=INK, width=2)
    _r(draw, *P(237, 370), *P(215, 282), fill=FILL2, outline=INK, width=2)
    _r(draw, *P(286, 385), *P(237, 309), fill=FILL2, outline=INK, width=2)
    _r(draw, *P(286, 340), *P(260, 314), fill=(50, 62, 76), outline=INK,
       width=2)
    _r(draw, *P(-40, 382), *P(-300, 247), fill=(206, 214, 222), outline=INK,
       width=3)
    _r(draw, *P(-67.5, 397), *P(-272.5, 381), fill=FILL, outline=INK, width=2)
    _r(draw, *P(33, 355), *P(-27, 265), fill=FILL2, outline=INK, width=2)
    dashed(draw, P(0, 540), P(0, 0), color=RED)
    dashed(draw, P(-620, 0), P(620, 0), color=RED)
    dim_h(draw, P(-270, 0)[0], P(230, 0)[0], oy + 540, "BASE L 500",
          ext_y=P(0, 300)[1])
    dim_h(draw, P(-311, 0)[0], P(289, 0)[0], oy + 575, "BODY L 600",
          ext_y=floor_y)
    dim_h(draw, P(-526, 0)[0], P(536, 0)[0], oy + 610, "LEG ENVELOPE 1062",
          ext_y=floor_y)
    dim_v(draw, P(0, 435)[1], P(0, 0)[1], ox + 535, "KNEE 435",
          ext_x=P(0, 0)[0], label_y=P(0, 200)[1])
    leader(draw, P(287, 347), (ox + 560, oy + 70), "CAMERA BARREL",
           size=13, align="right")
    leader(draw, P(-190, 397), (ox + 20, oy + 80), "BATTERY HATCH",
           size=13)
    leader(draw, P(-150, 435), (ox + 20, oy + 175),
           "FEMUR + ACTUATOR", size=13)
    text(draw, (ox + 34, oy + 10), "RIGHT SIDE VIEW  (FORWARD →)", size=21,
         bold=True)


def draw_detail_leg(draw, ox, oy):
    title_y = oy + 10
    text(draw, (ox + 34, title_y), "DETAIL A — ONE LEG (TYP. 8×, SCHEMATIC)",
         size=20, bold=True)
    x0, y0 = ox + 70, oy + 115
    p0 = (x0 + 15, y0 + 170)
    c1 = (x0 + 90, y0 + 170)
    p2 = (x0 + 205, y0 + 55)
    p3 = (x0 + 410, y0 + 245)
    p4 = (x0 + 515, y0 + 300)
    ground = p4[1] + 10
    draw.line([(ox + 25, ground), (ox + 620, ground)], fill=GREY, width=2)
    # hip bracket + coxa
    _r(draw, x0 - 15, y0 + 135, x0 + 45, y0 + 205, fill=FILL2, outline=INK,
       width=2)
    draw.line([c1, p0], fill=INK, width=16)
    draw.line([c1, p0], fill=FILL, width=9)
    # femur, tibia, tarsus
    for a, b, w in ((p0, p2, 10), (p2, p3, 10), (p3, p4, 8)):
        draw.line([a, b], fill=INK, width=w + 6)
        draw.line([a, b], fill=FILL, width=w)
    # hip yaw circle + joints
    draw.ellipse([p0[0] - 22, p0[1] - 22, p0[0] + 22, p0[1] + 22], fill=FILL2,
                 outline=INK, width=3)
    for q, r in ((p0, 17), (p2, 20), (p3, 18)):
        draw.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=FILL2,
                     outline=INK, width=3)
        draw.ellipse([q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5], fill=INK)
    # linear actuator above femur (from p0 to near p2)
    s1 = (p0[0] + 55, p0[1] - 32)
    s2 = (p2[0] - 5, p2[1] - 22)
    sm = (s1[0] + (s2[0] - s1[0]) * 0.6, s1[1] + (s2[1] - s1[1]) * 0.6)
    draw.line([s1, sm], fill=INK, width=16)
    draw.line([s1, sm], fill=(90, 96, 102), width=10)
    draw.line([sm, s2], fill=INK, width=6)
    draw.line([sm, s2], fill=FILL2, width=2)
    # passive ankle spring
    a0 = (p3[0] - 6, p3[1] - 20)
    a1 = (p4[0] - 42, p4[1] - 34)
    pts = [a0]
    for i in range(1, 8):
        t = i / 8.0
        pts.append((a0[0] + (a1[0] - a0[0]) * t,
                    a0[1] + (a1[1] - a0[1]) * t + (-7 if i % 2 else 7)))
    pts.append(a1)
    draw.line(pts, fill=GREEN, width=2)
    # foot pad
    _r(draw, p4[0] - 30, p4[1] - 8, p4[0] + 30, p4[1] + 10, fill=(76, 76, 80),
       outline=INK, width=2)
    # numbered balloons + short leader labels (kept inside frame)
    balloons = [
        (p0, (ox + 22, oy + 85), "1  HIP YAW"),
        (p2, (ox + 300, oy + 55), "3  KNEE"),
        (p3, (ox + 520, oy + 210), "4  ANKLE"),
        (p4, (ox + 520, oy + 355), "5  PAD"),
    ]
    for pt, lab, label in balloons:
        draw.ellipse([pt[0] - 11, pt[1] - 11, pt[0] + 11, pt[1] + 11],
                     fill=(255, 252, 240), outline=BLUE, width=2)
        text(draw, pt, label.split()[0], size=13, color=BLUE, bold=True,
             anchor="mm")
        draw.line([pt, lab], fill=BLUE, width=1)
        text(draw, (lab[0], lab[1] - 16), label, size=13, bold=True,
             color=INK)
    # actuator balloon 2
    mid = ((s1[0] + s2[0]) / 2, (s1[1] + s2[1]) / 2)
    draw.ellipse([mid[0] - 11, mid[1] - 11, mid[0] + 11, mid[1] + 11],
                 fill=(255, 252, 240), outline=BLUE, width=2)
    text(draw, mid, "2", size=13, color=BLUE, bold=True, anchor="mm")
    text(draw, (ox + 180, oy + 68), "2  LINEAR ACTUATOR", size=13,
         bold=True)
    # kinematic dims
    dim_h(draw, c1[0], p0[0], ground + 28, "—", ext_y=ground)
    dim_h(draw, p0[0], p2[0], ground + 28, "175", ext_y=ground)
    dim_h(draw, p2[0], p3[0], ground + 28, "135", ext_y=ground)
    dim_h(draw, p3[0], p4[0], ground + 28, "95", ext_y=ground)
    text(draw, (ox + 34, ground + 42),
         "Coxa 60 · femur 220 (175 h / 135 v) · tibia 334 (135 / 305) · "
         "tarsus 145 (95 / 110)", size=13, color=INK)
    ly = ground + 68
    legend = [
        "1  HIP YAW ACTUATOR — active DOF 1 (vertical axis, ±35°)",
        "2  LINEAR ACTUATOR on femur — active DOF 2 (hip pitch 0..55°)",
        "3  PASSIVE KNEE — torsion spring-damper, no motor",
        "4  PASSIVE ANKLE — spring link, no motor",
        "5  TPU FOOT PAD Ø64 × 16 mm (replaceable, bonded)",
        "Total: 8 legs = 16 active + 16 passive DOF; alternating tetrapod gait",
    ]
    for i, line in enumerate(legend):
        text(draw, (ox + 34, ly + i * 19), line, size=12,
             color=BLUE if i == 5 else INK, bold=(i == 5))


def build():
    os.makedirs(OUT, exist_ok=True)
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    # border + header
    d.rectangle([28, 28, W - 28, H - 28], outline=INK, width=4)
    d.rectangle([40, 40, W - 40, H - 40], outline=INK, width=1)
    text(d, (64, 62), "A_NICE_BOT / HABITAT LEARNER — EIGHT-LEGGED BIOMIMETIC BODY",
         size=40, bold=True)
    text(d, (66, 114),
         "CONCEPT ARRANGEMENT REV A  ·  UNITS: mm  ·  GENERAL TOLERANCE ±1.0  ·  "
         "THIRD-ANGLE PROJECTION  ·  2026-12-21",
         size=19, color=GREY)
    d.line([(64, 150), (W - 64, 150)], fill=INK, width=2)

    # view frames
    for rect, title in (
        ((60, 175, 1000, 980), "TOP"),
        ((60, 995, 1000, 1610), "FRONT"),
        ((1025, 175, 1680, 980), "SIDE"),
        ((1025, 995, 1680, 1610), "DETAIL A"),
        ((1700, 175, 2340, 1610), "DATA"),
    ):
        d.rectangle(rect, outline=(160, 168, 176), width=2)
    draw_top_view(d, 90, 200, 0.50)
    draw_front_view(d, 90, 1015, 0.50)
    draw_side_view(d, 1050, 200, 0.46)
    draw_detail_leg(d, 1055, 1015)

    # data column
    x = 1725
    y = 200
    text(d, (x, y), "SPECIFICATION (REV A)", size=22, bold=True, color=INK)
    y += 42
    rows = [
        ("Legs", "8 identical (4 pairs), azimuths 38/70/108/142°"),
        ("Leg span", "≈ 1230 mm tip-to-tip"),
        ("Body envelope", "≈ 600 L × 340 W mm (base 500 × 340)"),
        ("Height", "overall 467 mm; hip axis 300; knee 435"),
        ("Foot / ankle", "TPU pad Ø64; ankle axis 130 mm"),
        ("Active DOF", "16 (2 per leg: hip yaw + hip pitch)"),
        ("Passive DOF", "16 (knee torsion + ankle spring-damper)"),
        ("Mass target", "≈ 2.5 kg concept (to be refined in CAD)"),
        ("Chassis", "6061-T6 Al base/covers; PA12/carbon modules"),
        ("Leg links", "Al 6061 + carbon tube; brass bushings"),
        ("Actuators", "16× serial-bus servo / micro linear actuator"),
        ("Sensors", "2× stereo camera (124 mm), 2× ToF, 2× MEMS mic"),
        ("Audio out", "Ø80 mm circular speaker grille"),
        ("Power", "4S Li-ion pack in rear hatch; HV connector"),
        ("Gait", "Alternating tetrapod (4 support / 4 swing)"),
    ]
    for key, val in rows:
        text(d, (x, y), key, size=16, bold=True, color=BLUE)
        text(d, (x + 142, y), val, size=16, color=INK)
        y += 30
    y += 12
    d.line([(x, y), (W - 60, y)], fill=(160, 168, 176), width=1)
    y += 18
    text(d, (x, y), "NOTES", size=20, bold=True)
    y += 30
    notes = [
        "1. Concept layout only — not released for manufacture.",
        "2. 8 legs retained per ROAD-3 (spider-like form); 2 active DOF/leg",
        "   + passive compliance keeps actuator count at 16 (vs 24 for 3-DOF).",
        "3. Leg-loss tolerant gait and static stability margin to be",
        "   simulated in the next CAD iteration.",
        "4. No text/lettering is placed on the robot itself; markings in",
        "   this drawing are for engineering review only.",
        "5. Native SolidWorks assembly/drawing can be issued on the",
        "   Windows side (SOLIDWORKS installed on this device).",
    ]
    for line in notes:
        text(d, (x, y), line, size=15, color=INK)
        y += 24
    y += 18
    d.line([(x, y), (W - 60, y)], fill=(160, 168, 176), width=1)
    y += 16
    text(d, (x, y), "VIEW SCALES", size=18, bold=True)
    y += 26
    text(d, (x, y), "TOP / FRONT: 1:2  ·  SIDE: 1:2  ·  DETAIL A: SCHEMATIC",
         size=15, color=INK)
    y += 36
    text(d, (x, y), "DESIGN REFERENCES", size=18, bold=True)
    y += 26
    for line in (
        "Landkammer et al. 2016, Robotics 5(3):15",
        "Yang et al. 2019, J. Phys. Conf. Ser. 1314:012109",
        "Nie et al. 2024, Appl. Sci. 14(21):9809",
        "Manoonpong et al. 2021, Sensors 21(22):7609",
    ):
        text(d, (x, y), line, size=14, color=GREY)
        y += 21

    # title block bottom right
    tb = (1700, 1430, 2340, 1610)
    d.rectangle(tb, fill=(238, 239, 236), outline=INK, width=3)
    d.line([(1700, 1482), (2340, 1482)], fill=INK, width=2)
    d.line([(1700, 1532), (2340, 1532)], fill=INK, width=2)
    d.line([(1700, 1570), (2340, 1570)], fill=INK, width=1)
    d.line([(2070, 1482), (2070, 1610)], fill=INK, width=2)
    text(d, (1714, 1442), "TITLE:  HABITAT LEARNER — 8-LEG BIOMIMETIC SPIDER",
         size=19, bold=True)
    text(d, (1714, 1494), "DWG NO:  ANB-H3D-SPIDER-001     REV: A",
         size=17, bold=True)
    text(d, (1714, 1540), "DATE:  2026-12-21", size=15)
    text(d, (2084, 1494), "SHEET 1 / 1", size=17, bold=True)
    text(d, (2084, 1540), "UNITS: mm", size=15)
    text(d, (1714, 1578), "CONCEPT — NOT FOR MANUFACTURE", size=16,
         bold=True, color=RED)
    text(d, (2084, 1578), "DRAWN: ASSISTANT", size=14)

    png = os.path.join(OUT, "engineering_drawing.png")
    pdf = os.path.join(OUT, "engineering_drawing.pdf")
    img.save(png, "PNG")
    img.save(pdf, "PDF", resolution=150.0)
    print("wrote", png, pdf)


if __name__ == "__main__":
    build()
