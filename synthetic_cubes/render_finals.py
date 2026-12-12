import os

import bpy

BASE = "/Users/ericye/Documents/School/cv/project/CSE455-Project"
scene = bpy.context.scene
scene.render.resolution_percentage = 100
scene.cycles.samples = 48
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "METAL"
scene.cycles.device = "GPU"

for frame, tag in ((1, "nadir"), (100, "side")):
    scene.frame_set(frame)
    scene.render.filepath = os.path.join(BASE, f"synthetic_cubes/photo-texture-{tag}.png")
    bpy.ops.render.render(write_still=True)
    print("RENDERED", scene.render.filepath)
