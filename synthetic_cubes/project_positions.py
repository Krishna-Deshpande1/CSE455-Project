"""Project saved cube centers through the cameras in cube-counting.blend."""

import argparse
import json
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def project_layout(scene, camera, world_to_camera, cubes, width, height):
    positions = []
    for index, cube in enumerate(cubes):
        world_center = Vector(cube["location"])
        x, y, z = world_to_camera @ world_center
        # Blender cameras look down -Z with +Y up. The annotations use +Z forward and +Y down.
        projected = world_to_camera_view(scene, camera, world_center)
        in_front = z < 0
        image_x = projected.x * width if in_front else None
        image_y = (1 - projected.y) * height if in_front else None
        positions.append({
            "cube_index": index,
            "color": cube["color"],
            "camera_x": x,
            "camera_y": -y,
            "camera_z": -z,
            "image_x": image_x,
            "image_y": image_y,
            "center_in_frame": in_front and 0 <= image_x < width and 0 <= image_y < height,
        })
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", required=True, type=Path, help="Generator layouts.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="New JSONL file of projected positions")
    parser.add_argument("--view", choices=("nadir", "side", "both"), default="both")
    parser.add_argument("--percent", type=int, default=100, help="Render scale used by the generator")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    if not 1 <= args.percent <= 100:
        parser.error("--percent must be 1–100")

    scene = bpy.context.scene
    markers = {marker.camera.name.casefold(): marker for marker in scene.timeline_markers if marker.camera}
    views = ("nadir", "side") if args.view == "both" else (args.view,)
    if not set(views) <= markers.keys():
        raise RuntimeError("Open cube-counting.blend with the requested camera markers.")
    if scene.render.use_border and scene.render.use_crop_to_border:
        raise RuntimeError("Project positions with the full render frame.")

    render = scene.render
    width = max(1, render.resolution_x * args.percent // 100)
    height = max(1, render.resolution_y * args.percent // 100)
    with args.out.open("x", encoding="utf-8") as output:
        for view in views:
            marker = markers[view]
            scene.frame_set(marker.frame)
            if scene.camera != marker.camera:
                raise RuntimeError(f"Frame {marker.frame} did not select camera {marker.camera.name}.")
            camera = scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
            world_to_camera = camera.matrix_world.normalized().inverted()
            with args.layouts.open(encoding="utf-8") as layouts:
                for line in layouts:
                    record = json.loads(line)
                    positions = project_layout(scene, camera, world_to_camera, record["cubes"], width, height)
                    output.write(json.dumps({
                        "scene_id": record["scene_id"],
                        "camera_position": view,
                        "image_width": width,
                        "image_height": height,
                        "cube_positions": positions,
                    }, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
