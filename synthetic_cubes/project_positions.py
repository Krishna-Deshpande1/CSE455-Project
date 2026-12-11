"""Project saved cube centers and bounding boxes through the rendered cameras."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector


def cube_geometry(asset, depsgraph):
    mesh = asset.evaluated_get(depsgraph).data
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return vertices.reshape(-1, 3), edges.reshape(-1, 2), asset.scale.copy()


def project_bbox(cube, geometry, world_to_camera, projection, near, width, height):
    vertices, edges, scale = geometry
    pose = Matrix.LocRotScale(Vector(cube["location"]), Quaternion(cube["rotation_quaternion"]), scale)
    transform = np.asarray(world_to_camera @ pose, dtype=np.float64)
    points = vertices @ transform[:3, :3].T + transform[:3, 3]
    in_front = points[:, 2] <= -near
    if not in_front.any():
        return None
    if not in_front.all():
        # Keep edge intersections with the near plane when it cuts through the mesh.
        crossing = edges[in_front[edges[:, 0]] != in_front[edges[:, 1]]]
        start, end = points[crossing[:, 0]], points[crossing[:, 1]]
        fraction = (-near - start[:, 2]) / (end[:, 2] - start[:, 2])
        points = np.concatenate((points[in_front], start + fraction[:, None] * (end - start)))

    clip = points @ projection[:, :3].T + projection[:, 3]
    xy = clip[:, :2] / clip[:, 3, None]
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    return [
        (x_min + 1) * width / 2,
        (1 - y_max) * height / 2,
        (x_max + 1) * width / 2,
        (1 - y_min) * height / 2,
    ]


def project_layout(scene, camera, world_to_camera, projection, geometries, cubes, width, height):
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
            "bbox": project_bbox(
                cube, geometries[cube["color"]], world_to_camera, projection, camera.data.clip_start,
                width, height,
            ),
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
    reference = bpy.data.collections.get("Cubes")
    assets = {obj["cube_color"]: obj for obj in reference.objects if "cube_color" in obj} if reference else {}
    if not {"red", "black"} <= assets.keys():
        raise RuntimeError("The Cubes collection must contain both linking cube meshes.")

    render = scene.render
    width = max(1, render.resolution_x * args.percent // 100)
    height = max(1, render.resolution_y * args.percent // 100)
    with args.out.open("x", encoding="utf-8") as output:
        for view in views:
            marker = markers[view]
            scene.frame_set(marker.frame)
            if scene.camera != marker.camera:
                raise RuntimeError(f"Frame {marker.frame} did not select camera {marker.camera.name}.")
            depsgraph = bpy.context.evaluated_depsgraph_get()
            camera = scene.camera.evaluated_get(depsgraph)
            world_to_camera = camera.matrix_world.normalized().inverted()
            projection = np.asarray(camera.calc_matrix_camera(
                depsgraph, x=render.resolution_x, y=render.resolution_y,
                scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y,
            ), dtype=np.float64)
            geometries = {color: cube_geometry(asset, depsgraph) for color, asset in assets.items()}
            with args.layouts.open(encoding="utf-8") as layouts:
                for line in layouts:
                    record = json.loads(line)
                    positions = project_layout(
                        scene, camera, world_to_camera, projection, geometries, record["cubes"], width, height,
                    )
                    output.write(json.dumps({
                        "scene_id": record["scene_id"],
                        "camera_position": view,
                        "image_width": width,
                        "image_height": height,
                        "cube_positions": positions,
                    }, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
