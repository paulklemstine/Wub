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
    assert len(reg["models"]) >= 5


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
        joints = js["skins"][0].get("joints", [])
        assert len(joints) >= 15, f"{m['id']} rig too small: {len(joints)}"
        assert m["license"], f"{m['id']} missing license"


def test_model_ids_unique():
    reg = load_registry()
    ids = [m["id"] for m in reg["models"]]
    assert len(ids) == len(set(ids))
