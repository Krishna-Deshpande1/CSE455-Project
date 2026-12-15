from datetime import datetime, timezone

import collect


def test_cell_grid():
    cs = list(collect.cells())
    assert len(cs) == 46
    keys = {(r, n) for _, r, n, _ in cs}
    assert (1, 0.5) not in keys and (50, 2) not in keys and (35, 2) in keys
    assert (1, 1) in keys and (25, 2) in keys
    assert [c[0] for c in cs][0] == 1 and max(c[0] for c in cs) == 12


def test_black_counts():
    by = {(r, n): b for _, r, n, b in collect.cells()}
    assert by[(3, 0.5)] == 2   # ceil(1.5)
    assert by[(7, 0.5)] == 4   # ceil(3.5)
    assert by[(10, 0)] == 0
    assert by[(25, 2)] == 50
    assert by[(35, 2)] == 50   # capped, not 70


def test_ulid():
    a, b = collect.new_ulid(), collect.new_ulid()
    assert len(a) == 26 and set(a) <= set(collect._CROCKFORD) and a != b


def test_rows_roundtrip_schema():
    from datasets import Dataset

    cell = next(iter(collect.cells()))
    # 1x1 white PNG
    import cv2, numpy as np
    png = cv2.imencode(".png", np.full((4, 4, 3), 255, np.uint8))[1].tobytes()
    rows = collect.build_rows(cell, 2, "SCENE", "EXP", "hard",
                              {"nadir": png, "side": png},
                              datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert [r["camera_position"] for r in rows] == ["nadir", "side"]
    assert {r["camera_body"] for r in rows} == {"C920"}
    assert {r["arrangement"] for r in rows} == {"tossed"}
    ds = Dataset.from_list(rows, features=collect.features())
    assert len(ds) == 2 and ds[0]["human_annotator"] == [] and ds[0]["replicate"] == 2 and ds[0]["layout"] == "clustered"
    assert ds[0]["camera_position"] == "nadir" and ds[1]["camera_position"] == "side"
    assert ds[0]["scene_id"] == ds[1]["scene_id"] == "SCENE"
    assert ds[0]["experiment_id"] == ds[1]["experiment_id"] == "EXP"
