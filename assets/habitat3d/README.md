# Habitat 3D scene (Blender, first pass)

Standalone Blender 5.2 scene that mirrors the coordinates of
`core/habitat.py` in real metres (Z up), built as the first step toward a
real 3D engine / low-poly asset set for the bot's room.

## Files

- `build_scene.py` — builds the whole room procedurally and saves the
  `.blend`, exports `.glb`, and renders previews.
- `make_textures.py` — generates the two screen textures (no text/letters).
- `textures/tv_screen.png` — red ball on a warm table (640x360).
- `textures/phone_screen.png` — outdoor tree/sky/grass (360x640).
- `habitat3d.blend` — Blender scene (textures packed).
- `habitat3d.glb` — glTF 2.0 binary export for a renderer/engine.

Rebuild from the repository root:

```sh
blender -b --factory-startup -P assets/habitat3d/build_scene.py -- \
    assets/habitat3d/habitat3d.blend assets/habitat3d/habitat3d.glb \
    Diary/evidence-room3d-2026-12-21
```

Generate textures first if needed:

```sh
python assets/habitat3d/make_textures.py
```

## Layout (same frame as Habitat)

| object | position / size |
| --- | --- |
| room interior | x 0..6.0, y 0..5.2, z 0..2.8 m |
| TV | wall y=0, screen centre (3.0, ~0.10, 1.51), 2.05 x 1.18 m |
| console | x 1.55..4.45, y 0.43..1.0, top z 0.83 |
| buttons | (2.45, 0.72) blue TV, (3.55, 0.72) orange phone, top z ~0.97 |
| phone | (5.12, 1.95), screen centre z 1.26, 0.32 x 0.56 m, on side table |
| caregiver | (4.62, 2.86), ~1.78 m tall, facing the default agent eye |
| default camera | (3.0, 4.05, 1.55), looking -Y, 74 deg horizontal FOV |

No text, letters or labels appear in the scene or on either screen; the TV
shows only the red ball and the phone only the outdoor tree, sky and grass,
inherited from `Habitat._tv_image` / `_phone_image`.

New for the 3D pass (not in the 2D renderer): warm ceiling panel, point
light and floor lamp, board-and-batten wainscoting with chair rail, crown
moulding, wood-plank floor seams, a layered patterned rug, framed abstract
and botanical prints (no lettering), a closed panelled door, console plants,
books and book page blocks, a right-wall picture shelf with books and a
ceramic vase, a tall potted plant, a side table with shelf for the phone,
and a low-poly caregiver with ears, brows, mouth, collar and hair.

The learner itself (`Bot_Spider_Root` at the default agent pose 3.0, 4.05,
facing -Y) is an eight-legged biomimetic spider: two-part body (sensor
cephalothorax + pedicel + segmented abdomen), 8 sprawled legs with bronze
joints, hydraulic-style femur struts and soft rubber foot pads, stereo
cameras with amber iris rings, auxiliary sensors, microphones, a circular
speaker grille and a top status ring.  The humanoid remains the caregiver
NPC.  See `Diary/articles/2026-12-21-bot-spider-body.md` for the research
basis (Landkammer 2016; Yang 2019; Nie 2024; Pfeifer 2007; Duffy 2003;
Mobed 2024; Crowell 2019).

Preview renders are written to a `Diary/evidence-room3d-2026-12-21/` folder:
`bot_spider.png`, `overview.png`, `agent_view.png`, `reverse_view.png`,
`right_wall.png`.

The scene is not wired into the bot yet; it is a modelling/export baseline.
Next steps: import the GLB into a renderer, animate the TV ball and phone
life, map button presses and camera poses, then compare visual categories
against the ray-cast Habitat.
