"""Tests for the hard vocal-quality bank gate (verses/choruses, sung clean)."""
from __future__ import annotations

import json

from scripts.filter_vocal_quality import (
    filter_manifest,
    score_phrase,
    section_class,
)


def _seg(sid, start, dur, pitches, centroid=2500.0, loud=-12.0, silent=False):
    return {
        "id": sid, "stem": "vocals", "start": start, "duration": dur,
        "is_silent": silent, "pitches": pitches,
        "spectral_centroid": centroid, "loudness_max": loud,
    }


def _clear_pitches(root=0):
    return [1.0 if i == root else 0.1 for i in range(12)]


def _wandering_pitches(i):
    # ad-lib/shout: competing peaks that never settle on one pitch class
    v = [0.4] * 12
    v[i % 12] = 0.9
    v[(i * 5 + 3) % 12] = 0.85
    return v


def _phrase(pid="p01", section="GROOVE_A", start=0.0, end=8.0, vrms=-14.0):
    return {
        "id": pid, "section": section, "start_sec": start, "end_sec": end,
        "stems": {"vocals": {"file": "x.opus", "peak": 0.5, "rms_db": vrms}},
    }


def test_section_class():
    assert section_class("GROOVE_A") == "VERSE"
    assert section_class("groove_b") == "VERSE"
    assert section_class("DROP") == "CHORUS"
    assert section_class("PEAK") == "CHORUS"
    assert section_class("BUILDUP") == "OTHER"
    assert section_class("BREAKDOWN") == "OTHER"
    assert section_class("INTRO") == "OTHER"


def test_clear_verse_sung_passes():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(0)) for i in range(8)]
    keep, reason, detail = score_phrase(_phrase(), segs)
    assert keep, reason
    assert reason == "pass"
    assert detail["coverage"] == 1.0
    assert detail["score"] > 0.5


def test_chorus_passes():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(5)) for i in range(8)]
    keep, reason, _ = score_phrase(_phrase(section="DROP"), segs)
    assert keep, reason


def test_buildup_vocal_dropped_even_if_clear():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(0)) for i in range(8)]
    keep, reason, _ = score_phrase(_phrase(section="BUILDUP"), segs)
    assert not keep and reason.startswith("section:")


def test_breakdown_vocal_dropped_by_default():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(0)) for i in range(8)]
    keep, _, _ = score_phrase(_phrase(section="BREAKDOWN"), segs)
    assert not keep


def test_instrumental_buildup_kept():
    # No vocal segments at all in the window -> instrumental, always kept.
    keep, reason, detail = score_phrase(_phrase(section="BUILDUP"), [])
    assert keep and reason == "instrumental", (keep, reason)
    assert detail == {"section": "BUILDUP"}


def test_fragment_adlib_dropped_not_instrumental():
    # A lone 1.6s ad-lib in 8s: present (>= min_presence) but fragmentary.
    segs = [_seg("s0", 0.0, 1.6, _clear_pitches(0))]
    keep, reason, detail = score_phrase(_phrase(end=8.0), segs)
    assert not keep and reason == "low_coverage", (keep, reason)
    assert detail["coverage"] == 0.2


def test_noisy_shout_dropped_on_score():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _wandering_pitches(i), centroid=7500.0, loud=-1.5)
            for i in range(8)]
    keep, reason, detail = score_phrase(_phrase(section="DROP"), segs)
    assert not keep and reason == "low_score", detail
    assert detail["score"] < 0.5


def test_breath_only_phrase_dropped_on_coverage():
    # 2s of singing in 8s: present but fragmentary -> dropped (not instrumental).
    segs = [_seg("s0", 0.0, 1.0, _clear_pitches(0)),
            _seg("s1", 1.0, 1.0, _clear_pitches(0))]
    keep, reason, detail = score_phrase(_phrase(end=8.0), segs)
    assert not keep and reason == "low_coverage", detail
    assert detail["coverage"] == 0.25


def test_missing_analysis_kept_by_default_strict_drops(tmp_path):
    manifest = {"kits": [{"track_id": "nope", "style": "house",
                          "phrases": [_phrase("p1"), _phrase("p2"), _phrase("p3"),
                                      _phrase("p4"), _phrase("p5")]}]}
    out, report = filter_manifest(manifest, tmp_path)
    assert report["kits_out"] == 1 and report["reasons"].get("no_analysis_kept") == 5
    out2, report2 = filter_manifest(manifest, tmp_path, strict=True)
    assert report2["kits_out"] == 0
    assert report2["reasons"].get("no_analysis_strict") == 5
    assert out2["kits"] == []


def test_annotate_mode_keeps_everything_with_verdicts(tmp_path):
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(0)) for i in range(8)]
    proc = tmp_path / "t.json"
    proc.write_text(json.dumps({"segments": [
        {**s, "stem": "vocals", "track_id": "t"} for s in segs]}))
    import copy
    manifest = {"kits": [{"track_id": "t", "style": "house",
                          "phrases": [_phrase("p1", section="BUILDUP"),
                                      _phrase("p2", section="GROOVE_A"),
                                      # p3's window has no vocal segments: instrumental
                                      _phrase("p3", section="DROP", start=100.0, end=108.0)]}]}
    before = copy.deepcopy(manifest)
    out, report = filter_manifest(manifest, tmp_path, annotate=True)
    # nothing dropped, nothing mutated in place
    assert manifest == before
    assert len(out["kits"]) == 1 and len(out["kits"][0]["phrases"]) == 3
    vq = {p["id"]: p.get("vocal_quality") for p in out["kits"][0]["phrases"]}
    assert vq["p1"]["verdict"] == "drop" and vq["p1"]["reason"].startswith("section:")
    assert vq["p2"]["verdict"] == "pass"
    assert vq["p3"] is None  # instrumental: no sidecar
    assert report["kits_out"] == 1 and report["kits_dropped"] == 0


def test_kit_below_floor_dropped(tmp_path):
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(0)) for i in range(8)]
    proc = tmp_path / "t.json"
    proc.write_text(json.dumps({"segments": [
        {**s, "stem": "vocals", "track_id": "t"} for s in segs]}))
    manifest = {"kits": [{"track_id": "t", "style": "house",
                          "phrases": [_phrase("p1", section="BUILDUP"),
                                      _phrase("p2", section="BUILDUP"),
                                      _phrase("p3"),
                                      _phrase("p4"),
                                      _phrase("p5", section="INTRO")]}]}
    out, report = filter_manifest(manifest, tmp_path, min_phrases=4)
    # only p3/p4 survive (verse); kit drops below floor
    assert report["kits_out"] == 0 and report["kits_dropped"] == 1
    assert out["kits"] == []
    assert "vocal_filter" in out and out["vocal_filter"]["min_score"] == 0.50
