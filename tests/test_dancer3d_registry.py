"""Validate the 3D dancer model registry: every entry resolves to a real,
parseable, rigged GLB so the dropdown can never offer a dead model."""

import json
import struct
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
REGISTRY = FRONTEND / "public" / "models" / "dancers" / "registry.json"


def load_registry():
    with open(REGISTRY, encoding="utf-8") as f:
        return json.load(f)


def test_registry_lists_models():
    reg = load_registry()
    assert len(reg["models"]) >= 2


def parse_glb(path):
    data = Path(path).read_bytes()
    assert data[:4] == b"glTF", f"{path} is not a GLB"
    (clen, _ctype) = struct.unpack("<II", data[12:20])
    return json.loads(data[20 : 20 + clen])


def test_every_model_is_rigged():
    reg = load_registry()
    for m in reg["models"]:
        path = FRONTEND / "public" / m["file"]
        assert path.exists(), f"missing {path}"
        js = parse_glb(path)
        assert js.get("skins"), f"{m['id']} has no skeleton"
        # Segmented models (one mesh per outfit part) share a single
        # skeleton across skins; skins[0] alone may be a 1-joint segment.
        joints = max(len(s.get("joints", [])) for s in js["skins"])
        assert joints >= 15, f"{m['id']} rig too small: {joints}"
        assert m["license"], f"{m['id']} missing license"


def test_model_ids_unique():
    reg = load_registry()
    ids = [m["id"] for m in reg["models"]]
    assert len(ids) == len(set(ids))


def test_clips_exist_and_animate():
    reg = load_registry()
    clips = reg.get("clips", [])
    assert len(clips) >= 1, "no mocap clips registered"
    ids = [c["id"] for c in clips]
    assert len(ids) == len(set(ids)), "duplicate clip ids"
    for c in clips:
        path = FRONTEND / "public" / c["file"]
        assert path.exists(), f"missing {path}"
        js = parse_glb(path)
        anims = js.get("animations", [])
        assert anims, f"clip {c['id']} has no animations"
        tracks = sum(len(a.get("channels", [])) for a in anims)
        assert tracks >= 8, f"clip {c['id']} has too few tracks: {tracks}"
        names = [a.get("name") for a in anims]
        assert any("mixamo" in (n or "").lower() or len(n or "") > 0 for n in names), (
            f"clip {c['id']} has unnamed animations"
        )


def test_clip_moves_cover_program():
    # Every groove move (0-7) must map to a registered clip so the library
    # — not the procedural fallback — owns the whole routine.
    reg = load_registry()
    covered = set()
    for c in reg.get("clips", []):
        assert isinstance(c.get("moves"), list) and c["moves"], f"clip {c['id']} has no moves"
        for m in c["moves"]:
            assert isinstance(m, int) and 0 <= m <= 7, f"clip {c['id']} bad move {m}"
            covered.add(m)
    assert covered == set(range(8)), f"moves without a library dance: {sorted(set(range(8)) - covered)}"
