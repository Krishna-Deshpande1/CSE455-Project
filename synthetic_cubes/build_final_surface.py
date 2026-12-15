"""Rebuild the photo-surface material with a blurred extension and matched paper-gap lines.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b synthetic_cubes/cube-counting-photo-texture.blend \
      --python synthetic_cubes/build_final_surface.py
"""

import json
import os

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

BASE = "/Users/ericye/Documents/School/cv/project/CSE455-Project"
TEX = os.path.join(BASE, "synthetic_cubes/textures")
OUT = os.path.join(BASE, "synthetic_cubes/handoff_final_test.png")
BLEND = os.path.join(BASE, "synthetic_cubes/cube-counting-photo-texture.blend")

scene = bpy.context.scene
mat = bpy.data.materials["Photo table surface"]
nt = mat.node_tree
nodes, links = nt.nodes, nt.links

# ----------------------------------------------------------------------------- clean graph
for n in list(nodes):
    nodes.remove(n)

out_node = nodes.new("ShaderNodeOutputMaterial")
out_node.location = (1500, 0)
bsdf = nodes.new("ShaderNodeBsdfPrincipled")
bsdf.location = (1240, 0)
bsdf.inputs["Roughness"].default_value = 0.62
bsdf.inputs["Metallic"].default_value = 0.0
bsdf.inputs["Specular IOR Level"].default_value = 0.22
links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

uvm = nodes.new("ShaderNodeUVMap")
uvm.location = (-1600, 300)
uvm.uv_map = "UVMap"
uv_sep = nodes.new("ShaderNodeSeparateXYZ")
uv_sep.location = (-1430, 300)
links.new(uvm.outputs["UV"], uv_sep.inputs["Vector"])


def math(op, loc, a=None, b=None):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = loc
    if isinstance(a, (int, float)):
        n.inputs[0].default_value = float(a)
    elif a is not None:
        links.new(a, n.inputs[0])
    if isinstance(b, (int, float)):
        n.inputs[1].default_value = float(b)
    elif b is not None:
        links.new(b, n.inputs[1])
    return n


def maprange(loc, from_min, from_max, to_min, to_max, interp="LINEAR"):
    n = nodes.new("ShaderNodeMapRange")
    n.location = loc
    n.inputs["From Min"].default_value = from_min
    n.inputs["From Max"].default_value = from_max
    n.inputs["To Min"].default_value = to_min
    n.inputs["To Max"].default_value = to_max
    n.clamp = True
    n.interpolation_type = interp
    return n


U0, U1, V0, V1 = 0.012, 0.988, 0.035, 0.965
FEATHER = 0.03

# clamped UVs for the blurred plate (avoid the dark rim of the photo)
u_max = math("MAXIMUM", (-1200, 560), uv_sep.outputs["X"], U0)
u_min = math("MINIMUM", (-1040, 560), u_max.outputs[0], U1)
v_max = math("MAXIMUM", (-1200, 420), uv_sep.outputs["Y"], V0)
v_min = math("MINIMUM", (-1040, 420), v_max.outputs[0], V1)
blur_uv = nodes.new("ShaderNodeCombineXYZ")
blur_uv.location = (-860, 470)
links.new(u_min.outputs[0], blur_uv.inputs["X"])
links.new(v_min.outputs[0], blur_uv.inputs["Y"])

# sharp plate mask with a feathered edge
mu1 = maprange((-1200, 180), U0, U0 + FEATHER, 0.0, 1.0)
mu2 = maprange((-1000, 180), U1 - FEATHER, U1, 1.0, 0.0)
mv1 = maprange((-1200, 40), V0, V0 + FEATHER, 0.0, 1.0)
mv2 = maprange((-1000, 40), V1 - FEATHER, V1, 1.0, 0.0)
for node, sock in ((mu1, uv_sep.outputs["X"]), (mu2, uv_sep.outputs["X"]), (mv1, uv_sep.outputs["Y"]), (mv2, uv_sep.outputs["Y"])):
    links.new(sock, node.inputs["Value"])
mu = math("MULTIPLY", (-780, 200), mu1.outputs["Result"], mu2.outputs["Result"])
mv = math("MULTIPLY", (-780, 60), mv1.outputs["Result"], mv2.outputs["Result"])
mask = math("MULTIPLY", (-620, 130), mu.outputs[0], mv.outputs[0])

# distance outside the photo -> blur level
d1 = math("SUBTRACT", (-1200, -160), U0, uv_sep.outputs["X"])
d2 = math("SUBTRACT", (-1040, -160), uv_sep.outputs["X"], U1)
d3 = math("SUBTRACT", (-1200, -300), V0, uv_sep.outputs["Y"])
d4 = math("SUBTRACT", (-1040, -300), uv_sep.outputs["Y"], V1)
m1 = math("MAXIMUM", (-880, -160), d1.outputs[0], d2.outputs[0])
m2 = math("MAXIMUM", (-880, -300), d3.outputs[0], d4.outputs[0])
m3 = math("MAXIMUM", (-720, -220), m1.outputs[0], m2.outputs[0])
m4 = math("MAXIMUM", (-560, -220), m3.outputs[0], 0.0)
level = maprange((-360, -220), 0.002, 0.12, 0.0, 1.0)
links.new(m4.outputs[0], level.inputs["Value"])

# ----------------------------------------------------------------------------- textures
def load_tex(name, filename, colorspace, loc, uv_socket):
    t = nodes.new("ShaderNodeTexImage")
    t.name = name
    t.label = name
    t.location = loc
    t.image = bpy.data.images.load(os.path.join(TEX, filename), check_existing=True)
    t.image.colorspace_settings.name = colorspace
    t.extension = "CLIP"
    t.interpolation = "Linear"
    links.new(uv_socket, t.inputs["Vector"])
    return t


albedo = load_tex("Surface albedo", "foam_board_surface.jpg", "sRGB", (0, 620), uvm.outputs["UV"])
albedo16 = load_tex("Albedo blur16", "foam_board_surface_blur16.png", "sRGB", (-320, 800), blur_uv.outputs["Vector"])
albedo64 = load_tex("Albedo blur64", "foam_board_surface_blur64.png", "sRGB", (-320, 960), blur_uv.outputs["Vector"])
normal = load_tex("Surface normal", "foam_board_normal.jpg", "Non-Color", (0, 320), uvm.outputs["UV"])
normal16 = load_tex("Normal blur16", "foam_board_normal_blur16.png", "Non-Color", (-320, 500), blur_uv.outputs["Vector"])
normal64 = load_tex("Normal blur64", "foam_board_normal_blur64.png", "Non-Color", (-320, 660), blur_uv.outputs["Vector"])


def mix_rgb(name, blend, fac, c1, c2, loc):
    n = nodes.new("ShaderNodeMixRGB")
    n.name = name
    n.label = name
    n.blend_type = blend
    n.location = loc
    if isinstance(fac, (int, float)):
        n.inputs["Fac"].default_value = fac
    else:
        links.new(fac, n.inputs["Fac"])
    if isinstance(c1, tuple):
        n.inputs["Color1"].default_value = (*c1, 1.0)
    else:
        links.new(c1, n.inputs["Color1"])
    if isinstance(c2, tuple):
        n.inputs["Color2"].default_value = (*c2, 1.0)
    else:
        links.new(c2, n.inputs["Color2"])
    return n


albedo_blur = mix_rgb("Albedo blur mix", "MIX", level.outputs["Result"], albedo16.outputs["Color"], albedo64.outputs["Color"], (0, 860))
albedo_sharp = mix_rgb("Albedo sharp mix", "MIX", mask.outputs[0], albedo_blur.outputs["Color"], albedo.outputs["Color"], (320, 840))

normal_blur = mix_rgb("Normal blur mix", "MIX", level.outputs["Result"], normal16.outputs["Color"], normal64.outputs["Color"], (0, 560))
normal_sharp = mix_rgb("Normal sharp mix", "MIX", mask.outputs[0], normal_blur.outputs["Color"], normal.outputs["Color"], (320, 560))
normal_map = nodes.new("ShaderNodeNormalMap")
normal_map.location = (620, 560)
normal_map.inputs["Strength"].default_value = 0.9
links.new(normal_sharp.outputs["Color"], normal_map.inputs["Color"])
links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

# ----------------------------------------------------------------------------- paper-gap lines
coords = nodes.new("ShaderNodeTexCoord")
coords.name = "Paper seam coordinates"
coords.location = (-1200, -700)
obj_sep = nodes.new("ShaderNodeSeparateXYZ")
obj_sep.location = (-1020, -700)
links.new(coords.outputs["Object"], obj_sep.inputs["Vector"])

outside = math("SUBTRACT", (620, -700), 1.0, mask.outputs[0])
y_start = maprange((620, -860), 1.88, 2.02, 0.0, 1.0)
y_end = maprange((620, -1000), 17.65, 17.92, 1.0, 0.0)
links.new(obj_sep.outputs["Y"], y_start.inputs["Value"])
links.new(obj_sep.outputs["Y"], y_end.inputs["Value"])
y_ok = math("MULTIPLY", (800, -900), y_start.outputs["Result"], y_end.outputs["Result"])
gate = math("MULTIPLY", (960, -780), outside.outputs[0], y_ok.outputs[0])

# world-space seam centers / widths / per-line darkness measured from the plate
seams = (
    ("Seam left", -8.46, 0.035, 0.35),
    ("Seam mid", 2.00, 0.040, 0.76),
    ("Seam right", 11.92, 0.040, 0.76),
)
color_socket = albedo_sharp.outputs["Color"]
for index, (name, x_coord, width, darkness) in enumerate(seams):
    dx = math("SUBTRACT", (-800, -800 - index * 220), obj_sep.outputs["X"], x_coord)
    dist = math("ABSOLUTE", (-640, -800 - index * 220), dx.outputs[0])
    profile = maprange((-480, -800 - index * 220), 0.0, width, 1.0, 0.0, "SMOOTHSTEP")
    links.new(dist.outputs[0], profile.inputs["Value"])
    fac = math("MULTIPLY", (-300, -800 - index * 220), profile.outputs["Result"], gate.outputs[0])
    line_mix = mix_rgb(name, "MULTIPLY", fac.outputs[0], color_socket, (darkness, darkness, darkness + 0.01), (100, -780 - index * 220))
    color_socket = line_mix.outputs["Color"]

links.new(color_socket, bsdf.inputs["Base Color"])

# keep texture references relative inside the .blend
for img in bpy.data.images:
    if img.name != "Render Result":
        img.filepath = "//textures/" + os.path.basename(img.filepath)

bpy.ops.wm.save_as_mainfile(filepath=BLEND)

# ----------------------------------------------------------------------------- test render
scene.frame_set(100)
scene.render.resolution_percentage = 100
scene.cycles.samples = 32
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "METAL"
scene.cycles.device = "GPU"
scene.render.filepath = OUT
bpy.ops.render.render(write_still=True)

# measure the hand-off cross-sections
img = bpy.data.images.load(OUT, check_existing=False)
img.reload()
width, height = img.size
buf = np.empty(width * height * 4, dtype=np.float32)
img.pixels.foreach_get(buf)
gray = buf.reshape(height, width, 4)[::-1, :, :3].mean(axis=2)
bpy.data.images.remove(img)
cam = bpy.data.objects["Side"]
profiles = {}
for label, x_coord in (("left", -8.46), ("mid", 2.00), ("right", 11.92)):
    for tag, y_world, x_pixel in (("ext", 11.4, 610), ("photo", 10.4, 670)):
        co = world_to_camera_view(scene, cam, Vector((x_coord, y_world, 0.017)))
        y_pixel = int(round((1.0 - co.y) * height))
        row = gray[max(0, y_pixel - 12):y_pixel + 13, x_pixel - 1:x_pixel + 2].mean(axis=1)
        bg = np.median(np.r_[row[:3], row[-3:]])
        norm = row / bg
        profiles[f"{label}_{tag}"] = {
            "min": round(float(norm.min()), 3),
            "min_offset_px": int(np.argmin(norm)) - 12,
            "profile": [round(float(v), 3) for v in norm],
        }

print("FINAL_RESULT=" + json.dumps({
    "saved": bpy.data.filepath,
    "render": OUT,
    "nodes": len(nodes),
    "seams": seams,
    "profiles": profiles,
}))
