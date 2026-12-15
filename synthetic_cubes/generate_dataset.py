"""Generate cube poses and optionally render labeled images in Blender."""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import NamedTuple

RED_COUNTS = (1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 35, 50)
LAYOUTS = ("spread", "clustered", "stacked")
X_BOUNDS = (-9.6, 10.35)
Y_BOUNDS = (-5.15, 7.1)
PLUG_LENGTH = 0.205
HALF_WIDTH = 0.51
FLOOR_Z = 0.017
FOOTPRINT_DIAMETER_SQUARED = 4 * (HALF_WIDTH**2 + (HALF_WIDTH + PLUG_LENGTH / 2)**2)


class Pose(NamedTuple):
    color: str
    x: float
    y: float
    angle: float
    face: int
    base_z: float = FLOOR_Z
    level: int = 1

    @property
    def top_z(self):
        return self.base_z + (1.0 + PLUG_LENGTH if self.face < 2 else 1.0)


class Footprint(NamedTuple):
    x: float
    y: float
    axis_x: tuple[float, float]
    axis_y: tuple[float, float]
    half_x: float
    half_y: float


def footprint(pose):
    # A sideways connector shifts the center of the footprint.
    half_plug = PLUG_LENGTH / 2 if pose.face >= 2 else 0
    c, s = math.cos(pose.angle), math.sin(pose.angle)
    return Footprint(
        pose.x - half_plug * s,
        pose.y + half_plug * c,
        (c, s),
        (-s, c),
        HALF_WIDTH,
        HALF_WIDTH + half_plug,
    )


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def overlaps(a, b):
    delta = (b.x - a.x, b.y - a.y)
    if dot(delta, delta) > FOOTPRINT_DIAMETER_SQUARED:
        return False
    for axis in (a.axis_x, a.axis_y, b.axis_x, b.axis_y):
        radius_a = a.half_x * abs(dot(axis, a.axis_x)) + a.half_y * abs(dot(axis, a.axis_y))
        radius_b = b.half_x * abs(dot(axis, b.axis_x)) + b.half_y * abs(dot(axis, b.axis_y))
        if abs(dot(delta, axis)) >= radius_a + radius_b:
            return False
    return True


def spread_layout(colors, rng):
    poses = []
    occupied = []
    # Sparse reference tosses have more separation than the high-count tosses.
    min_spacing_squared = min(3.1, 7.15 / math.sqrt(len(colors))) ** 2
    for color in colors:
        face = rng.randrange(6)
        for _ in range(8000):
            pose = Pose(
                color, rng.uniform(*X_BOUNDS), rng.uniform(*Y_BOUNDS),
                rng.uniform(0, math.tau), face,
            )
            bounds = footprint(pose)
            if any(
                (pose.x - other.x) ** 2 + (pose.y - other.y) ** 2 < min_spacing_squared
                for other in poses
            ):
                continue
            if any(overlaps(bounds, other) for other in occupied):
                continue
            occupied.append(bounds)
            poses.append(pose)
            break
        else:
            return None
    return poses


def clustered_layout(colors, rng, *, row_lengths=()):
    center_x = rng.uniform(0.15, 1.65)
    center_y = rng.uniform(-1.55, 0.15)
    aspect = rng.uniform(0.82, 1.28)
    first = Pose(colors[0], center_x, center_y, rng.uniform(0, math.tau), rng.randrange(6))
    poses = [first]
    occupied = [footprint(first)]
    group_sizes = list(row_lengths) + [1] * (len(colors) - 1 - sum(row_lengths))
    next_color = 1
    for size in group_sizes:
        group_colors = colors[next_color:next_color + size]
        next_color += size
        face = rng.randrange(2, 6) if size > 1 else rng.randrange(6)
        candidates = []
        for attempt in range(700):
            if attempt < 360:
                neighbor = rng.choice(poses)
                angle = rng.uniform(0, math.tau)
                distance = rng.uniform(0.95, 1.65)
                x = neighbor.x + distance * math.cos(angle)
                y = neighbor.y + distance * math.sin(angle)
            else:
                x = rng.uniform(*X_BOUNDS)
                y = rng.uniform(*Y_BOUNDS)
            if not (X_BOUNDS[0] <= x <= X_BOUNDS[1] and Y_BOUNDS[0] <= y <= Y_BOUNDS[1]):
                continue
            angle = rng.uniform(0, math.tau)
            if size == 1:
                group = [Pose(group_colors[0], x, y, angle, face)]
            else:
                # The sideways plug points along local +Y. A unit step seats it in the next socket.
                dx, dy = -math.sin(angle), math.cos(angle)
                offsets = (i - (size - 1) / 2 for i in range(size))
                group = [
                    Pose(color, x + offset * dx, y + offset * dy, angle, face)
                    for color, offset in zip(group_colors, offsets)
                ]
                if not all(
                    X_BOUNDS[0] <= pose.x <= X_BOUNDS[1]
                    and Y_BOUNDS[0] <= pose.y <= Y_BOUNDS[1]
                    for pose in group
                ):
                    continue

            footprints = [footprint(pose) for pose in group]
            if any(overlaps(bounds, other) for bounds in footprints for other in occupied):
                continue
            score = ((x - center_x) / aspect) ** 2 + (y - center_y) ** 2
            candidates.append((score, group, footprints))
            if len(candidates) == 5:
                break
        if not candidates:
            return None
        _, group, footprints = min(candidates, key=lambda candidate: candidate[0])
        poses.extend(group)
        occupied.extend(footprints)
    return poses


def checked_placement(group, occupied):
    placement = []
    for pose in group:
        if not (X_BOUNDS[0] <= pose.x <= X_BOUNDS[1] and Y_BOUNDS[0] <= pose.y <= Y_BOUNDS[1]):
            return None
        bounds = footprint(pose)
        if any(
            pose.base_z < other.top_z - 1e-8
            and other.base_z < pose.top_z - 1e-8
            and overlaps(bounds, other_bounds)
            for other, other_bounds in occupied.items()
        ):
            return None
        placement.append((pose, bounds))
    return placement


def lift_group(poses, indices, supports, occupied):
    group = [poses[i] for i in indices]
    first, last = group[0], group[-1]
    center_x = (first.x + last.x) / 2
    center_y = (first.y + last.y) / 2
    # The plugs already fit their sockets within the group. Check it against the rest of the pile.
    neighbors = {pose: bounds for pose, bounds in occupied.items() if pose not in group}
    for support in sorted(supports, key=lambda p: (p.x - center_x) ** 2 + (p.y - center_y) ** 2):
        lifted = [
            pose._replace(
                x=support.x + (pose.x - center_x),
                y=support.y + (pose.y - center_y),
                base_z=support.top_z + (pose.base_z - first.base_z),
                level=support.level + 1 + (pose.level - first.level),
            )
            for pose in group
        ]
        placement = checked_placement(lifted, neighbors)
        if placement is None:
            continue
        for index, old_pose, new_pose in zip(indices, group, lifted):
            del occupied[old_pose]
            poses[index] = new_pose
        occupied.update(placement)
        return support
    return None


def stacked_layout(colors, rng):
    elevated = min(len(colors) - 1, max(2, round(len(colors) * rng.uniform(0.33, 0.46))))
    ground_count = len(colors) - elevated
    # Keep some elevated cubes for short stacks around the towers.
    tower_budget = min(elevated, max(2, round(0.7 * elevated)))
    tower_count = min(7, max(1, tower_budget // 3)) if tower_budget >= 2 else 0

    # Reserve loose ground cubes for the tower bases before allocating sideways rows.
    row_budget = min(len(colors) // 3, ground_count - max(tower_count, 1))
    row_lengths = []
    while row_budget >= 3 and len(row_lengths) < 3:
        length = rng.randint(3, min(5, row_budget))
        row_lengths.append(length)
        row_budget -= length

    poses = clustered_layout(colors[:ground_count], rng, row_lengths=row_lengths)
    if poses is None:
        return None

    # Rows follow the center cube. Choose tower bases among the inner loose cubes.
    row_groups = []
    first_loose = 1
    for length in row_lengths:
        row_groups.append(range(first_loose, first_loose + length))
        first_loose += length
    loose_bases = [0, *range(first_loose, ground_count)]
    inner_count = max(tower_count, (len(loose_bases) + 1) // 2)
    tower_bases = rng.sample(loose_bases[:inner_count], tower_count)
    supports = [pose for i, pose in enumerate(poses) if i not in tower_bases]
    tower_groups = []
    next_color = ground_count
    for i, base_index in enumerate(tower_bases):
        remaining_towers = tower_count - i - 1
        upper_count = rng.randint(2, min(4, tower_budget - 2 * remaining_towers))
        tower_budget -= upper_count
        base = poses[base_index]._replace(face=1)
        poses[base_index] = base
        tower_groups.append([base_index, *range(len(poses), len(poses) + upper_count)])
        # The upward plug fits into the next cube's socket at one body edge of spacing.
        for offset, color in enumerate(colors[next_color:next_color + upper_count], start=1):
            poses.append(base._replace(color=color, base_z=base.base_z + offset, level=offset + 1))
        next_color += upper_count

    occupied = {pose: footprint(pose) for pose in poses}
    # Center each lifted group over a loose cube with a flat side facing up.
    lift_supports = [poses[i] for i in loose_bases if i not in tower_bases and poses[i].face >= 2]
    loose_cube_count = len(colors) - next_color
    for groups in (row_groups, tower_groups):
        if not (groups and lift_supports and rng.random() < 0.7):
            continue
        rng.shuffle(groups)
        for indices in groups:
            group = {poses[i] for i in indices}
            remaining_supports = [pose for pose in supports if pose not in group]
            if len(remaining_supports) <= loose_cube_count:
                continue
            support = lift_group(poses, indices, lift_supports, occupied)
            if support is not None:
                lift_supports.remove(support)
                remaining_supports.remove(support)
                supports = remaining_supports
                break

    for color in colors[next_color:]:
        for _ in range(500):
            support = rng.choice(supports)
            direction = rng.uniform(0, math.tau)
            offset = rng.uniform(0.04, 0.27)
            x = support.x + offset * math.cos(direction)
            y = support.y + offset * math.sin(direction)
            face = rng.randrange(2, 6) if support.face == 0 else rng.randrange(6)
            pose = Pose(
                color, x, y, rng.uniform(0, math.tau), face, support.top_z, support.level + 1,
            )
            placement = checked_placement([pose], occupied)
            if placement is None:
                continue
            occupied.update(placement)
            poses.append(pose)
            supports.remove(support)
            if pose.level < 3:
                supports.append(pose)
            break
        else:
            return None
    return poses


def cube_transform(pose):
    lay_flat = (0, math.pi, math.pi / 2)[min(pose.face, 2)]
    cz, sz = math.cos(pose.angle / 2), math.sin(pose.angle / 2)
    cx, sx = math.cos(lay_flat / 2), math.sin(lay_flat / 2)
    # Each sideways face can land up now that the molded sides differ.
    twist_half_angle = max(pose.face - 2, 0) * math.pi / 4
    ct, st = math.cos(twist_half_angle), math.sin(twist_half_angle)
    w, x, y, z = cz * cx, cz * sx, sz * sx, sz * cx
    return {
        "color": pose.color,
        "location": [pose.x, pose.y, pose.base_z + 0.5 + (PLUG_LENGTH if pose.face == 0 else 0)],
        "rotation_quaternion": [w * ct - z * st, x * ct + y * st, y * ct - x * st, z * ct + w * st],
    }


def place_cubes(assets, collection, poses):
    import bpy

    for obj in list(collection.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for index, pose in enumerate(poses, start=1):
        color = pose["color"]
        obj = assets[color].copy()
        obj.name = f"Generated {color} {index:03d}"
        collection.objects.link(obj)
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = pose["rotation_quaternion"]
        obj.location = pose["location"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--images", type=int, default=1, help="Number of cube layouts")
    parser.add_argument("--seed", type=int, default=455)
    parser.add_argument("--red", type=int, help="Fixed red count, 1–50")
    parser.add_argument("--black", type=int, help="Fixed black count, 0–50")
    parser.add_argument(
        "--layout", choices=(*LAYOUTS, "mixed"), default="spread",
        help="Placement pattern, or mixed to cycle through the three patterns",
    )
    parser.add_argument(
        "--positions-only", action="store_true", help="Write transforms without rendering",
    )
    parser.add_argument(
        "--view", choices=("nadir", "side", "both"), default="nadir",
        help="Camera to render, or both cameras for each layout",
    )
    parser.add_argument(
        "--exposure-ev", type=float, nargs=2, metavar=("MIN", "MAX"),
        help="Exposure offsets in stops, sampled independently per image and camera",
    )
    parser.add_argument(
        "--format", choices=("png", "viewer-jpeg"), default="png",
        help="Lossless dataset format or Hugging Face viewer JPEG compression",
    )
    parser.add_argument("--percent", type=int, default=100, help="Render scale, 1–100")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--cache-refresh-scenes", type=int, default=0, metavar="N",
        help="Reuse the Cycles cache for N layouts at a time. 0 disables caching (default).",
    )
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    if args.images < 1 or args.samples < 1 or not 1 <= args.percent <= 100:
        parser.error("--images and --samples must be positive, and --percent must be 1–100")
    if args.cache_refresh_scenes < 0:
        parser.error("--cache-refresh-scenes must be zero or positive")
    if args.red is not None and not 1 <= args.red <= 50:
        parser.error("--red must be 1–50")
    if args.black is not None and not 0 <= args.black <= 50:
        parser.error("--black must be 0–50")
    if args.exposure_ev is not None:
        low, high = args.exposure_ev
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            parser.error("--exposure-ev needs two finite values in increasing order")
    return args


def generate_layouts(args, path):
    builders = {
        "spread": spread_layout,
        "clustered": clustered_layout,
        "stacked": stacked_layout,
    }
    rng = random.Random(args.seed)
    with path.open("x", encoding="utf-8") as layouts:
        for i in range(args.images):
            n_red = args.red if args.red is not None else rng.choice(RED_COUNTS)
            black_counts = (0, math.ceil(n_red / 2), n_red, min(2 * n_red, 50))
            n_black = args.black if args.black is not None else rng.choice(sorted(set(black_counts)))
            colors = ["red"] * n_red + ["black"] * n_black
            rng.shuffle(colors)
            layout = LAYOUTS[i % len(LAYOUTS)] if args.layout == "mixed" else args.layout
            for _ in range(8):
                poses = builders[layout](colors, rng)
                if poses is not None:
                    break
            else:
                raise RuntimeError(
                    f"Could not place {n_red} red and {n_black} black cubes for a {layout} layout."
                )
            record = {
                "scene_id": f"cube_{i:05d}",
                "layout": layout,
                "n_red": n_red,
                "n_black": n_black,
                "render_seed": rng.randrange(1 << 20),
                "cubes": [cube_transform(pose) for pose in poses],
            }
            layouts.write(json.dumps(record) + "\n")


def render_layouts(args, output, path):
    import bpy

    reference = bpy.data.collections.get("Cubes")
    if reference is None:
        raise RuntimeError("Open cube-counting.blend before running this script.")
    assets = {obj["cube_color"]: obj for obj in reference.objects if "cube_color" in obj}
    if not {"red", "black"} <= assets.keys():
        raise RuntimeError("The Cubes collection must contain both linking cube materials.")
    paired = args.view == "both"
    views = ("nadir", "side") if paired else (args.view,)
    setups = [
        scene for scene in bpy.data.scenes
        if scene.collection.children.get(reference.name) == reference
    ]
    viewpoints = {
        scene.camera.name.casefold(): (scene, None) for scene in setups if scene.camera
    }
    viewpoints.update({
        marker.camera.name.casefold(): (scene, marker.frame)
        for scene in setups for marker in scene.timeline_markers if marker.camera
    })
    exposure_bases = {}
    for view in views:
        if view not in viewpoints:
            raise RuntimeError(f"Open the cube-counting.blend that contains the {view} view.")
        scene, frame = viewpoints[view]
        if frame is not None:
            scene.frame_set(frame)
        exposure_bases[view] = scene.view_settings.exposure

    if args.exposure_ev is not None:
        low, high = args.exposure_ev
        for view, base in exposure_bases.items():
            scene, _ = viewpoints[view]
            limits = scene.view_settings.bl_rna.properties["exposure"]
            if base + low < limits.hard_min or base + high > limits.hard_max:
                raise ValueError(f"The requested offsets exceed Blender's exposure range for {view}.")

    reference.hide_render = True
    generated = bpy.data.collections.new("Generated cubes")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    viewer_jpeg = args.format == "viewer-jpeg"
    suffix = ".jpg" if viewer_jpeg else ".png"
    cache_refresh_scenes = getattr(args, "cache_refresh_scenes", 0)
    render_scenes = {viewpoints[view][0] for view in views}
    for scene in render_scenes:
        scene.collection.children.link(generated)
        scene.render.resolution_percentage = args.percent
        scene.cycles.samples = args.samples
        scene.cycles.device = "GPU"
        scene.cycles.denoising_use_gpu = True
        # Cycles can lose materials during long cached renders (Blender #166795).
        scene.render.use_persistent_data = False
        scene.render.image_settings.file_format = "JPEG" if viewer_jpeg else "PNG"
        if viewer_jpeg:
            scene.render.image_settings.color_mode = "RGB"
            scene.render.image_settings.quality = 75


    with path.open(encoding="utf-8") as layouts, (output / "labels.csv").open(
        "x", newline="", encoding="utf-8",
    ) as manifest:
        labels = csv.writer(manifest)
        columns = ("image", "n_red", "n_black", "camera_position")
        columns = (*columns, "scene_id", "layout") if paired else (*columns, "layout")
        if args.exposure_ev is not None:
            columns = (*columns, "exposure_ev")
        labels.writerow(columns)
        for scene_index, line in enumerate(layouts):
            if cache_refresh_scenes and scene_index % cache_refresh_scenes == 0:
                for scene in render_scenes:
                    # Disabling Persistent Data releases the idle Cycles session immediately.
                    scene.render.use_persistent_data = False
                    scene.render.use_persistent_data = True
            record = json.loads(line)
            place_cubes(assets, generated, record["cubes"])
            scene_id = record["scene_id"]
            for view in views:
                scene, frame = viewpoints[view]
                if frame is not None:
                    scene.frame_set(frame)
                stem = f"{scene_id}_{view}" if paired else scene_id
                filename = f"{stem}{suffix}"
                scene.cycles.seed = record["render_seed"]
                scene.render.filepath = str(output / filename)
                if args.exposure_ev is not None:
                    exposure_rng = random.Random(f"{record['render_seed']}:{view}")
                    scene.view_settings.exposure = exposure_bases[view] + exposure_rng.uniform(*args.exposure_ev)
                    if frame is not None:
                        scene.view_settings.keyframe_insert(data_path="exposure", frame=frame)
                bpy.ops.render.render(scene=scene.name, write_still=True)
                if not (output / filename).is_file():
                    raise RuntimeError(f"Blender did not write {filename}")
                row = (filename, record["n_red"], record["n_black"], view)
                layout = record["layout"]
                row = (*row, scene_id, layout) if paired else (*row, layout)
                if args.exposure_ev is not None:
                    row = (*row, scene.view_settings.exposure)
                labels.writerow(row)
                manifest.flush()


def main():
    args = parse_args()
    if not args.positions_only:
        try:
            import bpy
        except ModuleNotFoundError:
            raise SystemExit("Run the script in Blender to render, or use --positions-only.") from None
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")

    path = output / "layouts.jsonl"
    generate_layouts(args, path)
    if not args.positions_only:
        render_layouts(args, output, path)


if __name__ == "__main__":
    main()
