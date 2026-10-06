"""
train_ticket_tag.py -- procedural Blender (bpy) build of the Train Ticket Tag charm.

Run:   python3 train_ticket_tag.py                       -> previews only
       python3 train_ticket_tag.py --export tag.glb      -> previews + GLB
       python3 train_ticket_tag.py --no-render           -> mesh checks only

Everything you would tune is in the TWEAKABLE block. Units: meters, 1 artboard px = PX_TO_M.
Final orientation (glTF): +Y up, front face toward +Z, origin at the centre of the chain hole.
"""
import sys, os, math, json, argparse

# =====================================================================
# TWEAKABLE NUMBERS
# =====================================================================
# --- artboard (px) -> meters
ARTBOARD_W_PX, ARTBOARD_H_PX = 600, 900
CHARM_HEIGHT_M   = 0.40                      # 900 px  -> 0.40 m   (1 px = 0.444 mm)

# --- body
THICKNESS        = 0.05                      # m, body depth (0.03 - 0.08 allowed)
CORNER_R_PX      = 40
HOLE_D_PX        = 44
HOLE_Y_PX        = 70                        # hole centre, px from the top
NOTCH_W_PX       = 60                        # semicircle width -> radius = 30 px
NOTCH_Y_FRAC     = 0.62                      # notch centre, fraction of height from the top

# --- chrome edge bevel (applied to every sharp edge of the body)
BEVEL_WIDTH      = 0.004                     # m
BEVEL_SEGMENTS   = 4
BEVEL_PROFILE    = 0.7                       # 0.5 = round, higher = fuller

# --- cream rim (raised border on the front face, follows outline + notches)
RIM_INSET_PX     = 14                        # distance from the edge to the rim's outer side
RIM_WIDTH_PX     = 8
RIM_HEIGHT       = 0.0035                    # m above the body front face

# --- red stamp + cream glyph
STAMP_D_PX       = 220
STAMP_CY_PX      = 640                       # stamp centre, px from the top (lower half)
STAMP_HEIGHT     = 0.006                     # m above the body front face
STAMP_BEVEL      = 0.001
STAMP_RING_ON    = True                      # thin cream ring inside the stamp edge
STAMP_RING_INSET_PX, STAMP_RING_W_PX = 10, 6
GLYPH_CHAR       = "俞"                  # 俞
GLYPH_HEIGHT_PX  = 118                       # glyph bounding-box height
GLYPH_HEIGHT     = 0.004                     # m above the stamp face
FONT_PATH        = "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc"
FONT_INDEX       = 2                         # 2 = Simplified Chinese face in the .ttc
SINK             = 0.0004                    # raised parts start this far inside the body (no coplanar faces)

# --- colours (sRGB hex)
BLUE, INK, RED, CREAM = "#1a52d4", "#1a2744", "#c8001e", "#f5f0e6"

# --- materials (PBR)
ENAMEL_ROUGHNESS = 0.12
ENAMEL_COAT      = 1.0                       # clearcoat weight (glossy glaze)
ENAMEL_COAT_ROUGH = 0.03
CREAM_ROUGHNESS  = 0.30
CREAM_COAT       = 0.5
CHROME_COLOR     = "#e4e6ec"
CHROME_METALNESS = 1.0
CHROME_ROUGHNESS = 0.12

# --- mesh quality
CIRCLE_RES       = 64                        # segments per quarter circle (shapely resolution)
SMOOTH_ANGLE_DEG = 35

# --- preview render
PREVIEW_W, PREVIEW_H, PREVIEW_SAMPLES = 640, 900, 40
LIGHT_GAIN       = 0.10                      # overall preview light strength (1.0 = very bright)
WORLD_STRENGTH   = 0.35                      # ambient light / background brightness
# =====================================================================

import bpy, bmesh
from mathutils import Matrix, Vector
from shapely.geometry import box, Point, Polygon, MultiPolygon
from shapely.geometry.polygon import orient
from shapely import affinity
from shapely.ops import unary_union

S = CHARM_HEIGHT_M / ARTBOARD_H_PX           # meters per px
MID_Z = THICKNESS / 2                        # front face z (before orientation)


def hex_lin(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


# ---------------------------------------------------------------- 2D shapes (artboard px, y down)
def build_shapes():
    rr = box(0, 0, ARTBOARD_W_PX, ARTBOARD_H_PX).buffer(-CORNER_R_PX).buffer(CORNER_R_PX, resolution=CIRCLE_RES)
    ny = ARTBOARD_H_PX * NOTCH_Y_FRAC
    nr = NOTCH_W_PX / 2
    notches = unary_union([Point(0, ny).buffer(nr, resolution=CIRCLE_RES),
                           Point(ARTBOARD_W_PX, ny).buffer(nr, resolution=CIRCLE_RES)])
    outer = rr.difference(notches)
    hole = Point(ARTBOARD_W_PX / 2, HOLE_Y_PX).buffer(HOLE_D_PX / 2, resolution=CIRCLE_RES)
    body = outer.difference(hole)
    rim = outer.buffer(-RIM_INSET_PX).difference(outer.buffer(-(RIM_INSET_PX + RIM_WIDTH_PX)))
    cx, cy, r = ARTBOARD_W_PX / 2, STAMP_CY_PX, STAMP_D_PX / 2
    stamp = Point(cx, cy).buffer(r, resolution=CIRCLE_RES)
    ring = (Point(cx, cy).buffer(r - STAMP_RING_INSET_PX, resolution=CIRCLE_RES)
            .difference(Point(cx, cy).buffer(r - STAMP_RING_INSET_PX - STAMP_RING_W_PX, resolution=CIRCLE_RES)))
    return dict(body=body, rim=rim, stamp=stamp, ring=ring, glyph=glyph_polygon(cx, cy))


def _flatten(ops, steps=14):
    contours, cur, pos = [], [], None
    for op, args in ops:
        if op == "moveTo":
            cur, pos = [args[0]], args[0]
        elif op == "lineTo":
            cur.append(args[0]); pos = args[0]
        elif op == "curveTo":
            for i in range(0, len(args), 3):
                p0, (c1, c2, p3) = pos, args[i:i + 3]
                for k in range(1, steps + 1):
                    t = k / steps; u = 1 - t
                    cur.append((u**3*p0[0] + 3*u*u*t*c1[0] + 3*u*t*t*c2[0] + t**3*p3[0],
                                u**3*p0[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t**3*p3[1]))
                pos = p3
        elif op == "qCurveTo":
            pts = list(args)
            offs, end = pts[:-1], pts[-1]
            for i, c in enumerate(offs):
                nxt = end if i == len(offs) - 1 else ((c[0] + offs[i+1][0]) / 2, (c[1] + offs[i+1][1]) / 2)
                p0 = pos
                for k in range(1, steps + 1):
                    t = k / steps; u = 1 - t
                    cur.append((u*u*p0[0] + 2*u*t*c[0] + t*t*nxt[0], u*u*p0[1] + 2*u*t*c[1] + t*t*nxt[1]))
                pos = nxt
        elif op in ("closePath", "endPath"):
            if len(cur) > 2: contours.append(cur)
            cur = []
    return contours


def glyph_polygon(cx, cy):
    from fontTools.ttLib import TTFont
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    f = TTFont(FONT_PATH, fontNumber=FONT_INDEX)
    gs, cmap = f.getGlyphSet(), f.getBestCmap()
    name = cmap[ord(GLYPH_CHAR)]
    pen = DecomposingRecordingPen(gs)
    gs[name].draw(pen)
    geom = Polygon()
    for c in _flatten(pen.value):                 # even-odd: counters (holes) cancel out
        p = Polygon(c).buffer(0)
        if not p.is_empty:
            geom = geom.symmetric_difference(p)
    x0, y0, x1, y1 = geom.bounds
    s = GLYPH_HEIGHT_PX / (y1 - y0)
    gx, gy = (x0 + x1) / 2, (y0 + y1) / 2
    return affinity.affine_transform(geom, [s, 0, 0, -s, cx - gx * s, cy + gy * s])   # font y-up -> artboard y-down


def to_local(geom):
    """artboard px (y down) -> meters, origin at the chain-hole centre, y up."""
    return affinity.affine_transform(geom, [S, 0, 0, -S, -ARTBOARD_W_PX / 2 * S, HOLE_Y_PX * S])


# ---------------------------------------------------------------- 3D from 2D
def extrude_geom(geom, z0, z1):
    """Closed solid between z0 and z1 for a shapely (Multi)Polygon (meters). Returns a bmesh."""
    bm = bmesh.new()
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for poly in polys:
        if poly.is_empty or poly.area <= 0:
            continue
        poly = orient(poly, 1.0)
        cu = bpy.data.curves.new("tmp", "CURVE")
        cu.dimensions = "2D"; cu.fill_mode = "BOTH"; cu.extrude = (z1 - z0) / 2
        for ring in [poly.exterior] + list(poly.interiors):
            pts = list(ring.coords)[:-1]
            sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1); sp.use_cyclic_u = True
            for p, (x, y) in zip(sp.points, pts):
                p.co = (x, y, 0, 1)
        ob = bpy.data.objects.new("tmp", cu)
        bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        me.transform(Matrix.Translation((0, 0, (z0 + z1) / 2)))
        bm.from_mesh(me)
        bpy.data.objects.remove(ob); bpy.data.curves.remove(cu); bpy.data.meshes.remove(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def finish(name, bm, mats, cap_mat=0, side_mat=0, bevel=None, bevel_mat=-1):
    """bmesh -> object: material ids, optional bevel, smooth shading, final glTF orientation."""
    for f in bm.faces:
        f.material_index = cap_mat if abs(f.normal.z) > 0.9 else side_mat
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in mats: me.materials.append(m)
    if bevel:
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = bevel; md.segments = BEVEL_SEGMENTS if bevel == BEVEL_WIDTH else 2
        md.profile = BEVEL_PROFILE if bevel == BEVEL_WIDTH else 0.5
        md.limit_method = "ANGLE"; md.angle_limit = math.radians(30)
        md.material = bevel_mat
        me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        ob.modifiers.clear(); old = ob.data; ob.data = me2; bpy.data.meshes.remove(old)
        me = me2
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    me.transform(Matrix.Rotation(math.pi / 2, 4, "X"))      # artboard-up (+y) -> +Z blender ; front (+z) -> -Y blender == +Z in glTF
    me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(SMOOTH_ANGLE_DEG))
    me.update()
    return ob


# ---------------------------------------------------------------- materials
def make_mat(name, hex_, metallic, rough, coat=0.0, coat_rough=0.03):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*hex_lin(hex_), 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    for k, v in (("Coat Weight", coat), ("Coat Roughness", coat_rough)):
        if k in b.inputs: b.inputs[k].default_value = v
    m.diffuse_color = (*hex_lin(hex_), 1)
    return m


# ---------------------------------------------------------------- checks
def check(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    nonman = sum(1 for e in bm.edges if not e.is_manifold)
    bound = sum(1 for e in bm.edges if e.is_boundary)
    loose = sum(1 for v in bm.verts if not v.link_faces)
    vol = bm.calc_volume(signed=True)
    r = dict(object=ob.name, verts=len(bm.verts), faces=len(bm.faces), non_manifold_edges=nonman,
             boundary_edges=bound, loose_verts=loose, signed_volume_mm3=round(vol * 1e9, 1),
             normals_outward=vol > 0, closed=(nonman == 0 and loose == 0))
    bm.free()
    return r


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sh = {k: to_local(v) for k, v in build_shapes().items()}
    enamel_blue = make_mat("enamel_blue", BLUE, 0.0, ENAMEL_ROUGHNESS, ENAMEL_COAT, ENAMEL_COAT_ROUGH)
    enamel_red = make_mat("enamel_red", RED, 0.0, ENAMEL_ROUGHNESS, ENAMEL_COAT, ENAMEL_COAT_ROUGH)
    cream = make_mat("enamel_cream", CREAM, 0.0, CREAM_ROUGHNESS, CREAM_COAT, 0.1)
    chrome = make_mat("chrome", CHROME_COLOR, CHROME_METALNESS, CHROME_ROUGHNESS)

    zf = THICKNESS / 2
    objs = []
    objs.append(finish("ticket_body", extrude_geom(sh["body"], -zf, zf), [enamel_blue, chrome],
                       cap_mat=0, side_mat=1, bevel=BEVEL_WIDTH, bevel_mat=1))
    objs.append(finish("ticket_rim", extrude_geom(sh["rim"], zf - SINK, zf + RIM_HEIGHT), [cream], bevel=None))
    objs.append(finish("stamp_disc", extrude_geom(sh["stamp"], zf - SINK, zf + STAMP_HEIGHT), [enamel_red], bevel=STAMP_BEVEL))
    zs = zf + STAMP_HEIGHT
    if STAMP_RING_ON:
        objs.append(finish("stamp_ring", extrude_geom(sh["ring"], zs - SINK, zs + GLYPH_HEIGHT), [cream], bevel=None))
    objs.append(finish("stamp_glyph", extrude_geom(sh["glyph"], zs - SINK, zs + GLYPH_HEIGHT), [cream], bevel=None))

    root = bpy.data.objects.new("TrainTicketTag", None)
    bpy.context.scene.collection.objects.link(root)
    for o in objs: o.parent = root
    return root, objs


def report(objs):
    out = [check(o) for o in objs]
    body = objs[0]
    vs = [v.co for v in body.data.vertices]
    xs, ys, zs_ = [v.x for v in vs], [v.y for v in vs], [v.z for v in vs]
    # gltf frame: x = x, y = blender z, z = -blender y
    bb = dict(x=(min(xs), max(xs)), y=(min(zs_), max(zs_)), z=(-max(ys), -min(ys)))
    hole = [v for v in vs if math.hypot(v.x, v.z) < (HOLE_D_PX / 2 + 3) * S]      # vertices of the hole wall
    hx = sum(v.x for v in hole) / len(hole); hy = sum(v.z for v in hole) / len(hole)
    size = [bb[a][1] - bb[a][0] for a in "xyz"]
    centre = [(bb[a][0] + bb[a][1]) / 2 for a in "xyz"]
    info = dict(
        body_size_m=[round(s, 4) for s in size],
        body_centre_local_m=[round(c, 4) for c in centre],
        hole_centre_local_m=[round(hx, 5), round(hy, 5)],
        hole_diameter_m=round(HOLE_D_PX * S, 4),
        anchorY=0.0,
        collider_cuboid_half_extents=[round(s / 2, 4) for s in size],
        collider_offset_m=[round(c, 4) for c in centre],
        checks=out)
    return info


# ---------------------------------------------------------------- preview render
def render_previews(out_dir):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = PREVIEW_SAMPLES
    try:
        sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception: pass
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = PREVIEW_W, PREVIEW_H, 100
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w"); w.use_nodes = True; sc.world = w
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.62, 0.64, 0.70, 1); bg.inputs[1].default_value = WORLD_STRENGTH

    target = Vector((0, 0, -(CHARM_HEIGHT_M / 2 - HOLE_Y_PX * S)))     # charm centre, blender coords (Z up)

    def light(name, loc, size, size_y, energy):
        d = bpy.data.lights.new(name, "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y, d.energy = size, size_y, energy * LIGHT_GAIN
        o = bpy.data.objects.new(name, d); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    light("key",  (-0.8, -1.0, 0.25), 0.7, 0.7, 260)
    light("fill", (0.9, -0.9, -0.2), 0.8, 0.8, 120)
    light("top",  (0.0, -0.5, 0.7), 0.9, 0.18, 220)
    light("rim",  (0.6, 0.7, 0.1), 0.6, 0.6, 160)

    def cam(name, loc, ortho=None, lens=85):
        c = bpy.data.cameras.new(name)
        if ortho: c.type = "ORTHO"; c.ortho_scale = ortho
        else: c.lens = lens
        o = bpy.data.objects.new(name, c); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return o

    az, el, dist = math.radians(38), math.radians(12), 1.15
    views = {"front": cam("front", (0, -2, target.z), ortho=0.47),
             "three_quarter": cam("tq", target + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist)}
    paths = {}
    for k, c in views.items():
        sc.camera = c; sc.render.filepath = os.path.join(out_dir, f"preview_{k}.png")
        bpy.ops.render.render(write_still=True); paths[k] = sc.render.filepath
    return paths


def export_glb(path, root, objs):
    for o in bpy.context.scene.objects: o.select_set(False)
    for o in [root] + objs: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True,
                              export_apply=True, export_materials="EXPORT", export_normals=True,
                              export_cameras=False, export_lights=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out"); ap.add_argument("--export"); ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(sys.argv[1:])
    os.makedirs(a.out_dir, exist_ok=True)
    root, objs = build()
    info = report(objs)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    if not a.no_render: print(render_previews(a.out_dir))
    if a.export: export_glb(a.export, root, objs); print("exported", a.export)
