"""Tests for vocal-bank curation (verse/chorus sung slices only)."""
from __future__ import annotations

from scripts.curate_vocal_bank import (
    category_of,
    chroma_focus,
    curate,
    harshness,
    score_slice,
    section_at_bar,
    slice_score,
)


def _clear_pitches(root=0):
    return [1.0 if i == root else 0.1 for i in range(12)]


def _doc(*, key="C major", bpm=120.0, segs=(), tatums=()):
    return {"filename": "t.mp3", "bpm": bpm, "key": key,
            "segments": list(segs), "tatums": list(tatums)}


def _seg(sid, start, dur, pitches, centroid=2500.0, loud=-12.0, silent=False):
    return {"id": sid, "stem": "vocals", "start": start, "duration": dur,
            "is_silent": silent, "pitches": pitches,
            "spectral_centroid": centroid, "loudness_max": loud}


def _tatums(n_bars):
    out = []
    for b in range(n_bars):
        for tp in range(16):
            out.append({"start": (b * 16 + tp) * 0.125, "duration": 0.125,
                        "bar_position": b, "beat_position": tp // 4, "tatum_position": tp % 4})
    return out


def _spans_doc():
    # 32 bars; spans GROOVE_A 0-16, DROP 16-24, BUILDUP 24-32 via section_arcs
    # needs real segments; instead tests use section_at_bar directly.
    return _doc(tatums=_tatums(32))


def test_category_of():
    assert category_of("DROP") == "CHORUS"
    assert category_of("PEAK") == "CHORUS"
    assert category_of("GROOVE_A") == "VERSE"
    assert category_of("groove_b") == "VERSE"
    assert category_of("BUILDUP") == "BUILDUP"
    assert category_of("BREAKDOWN") == "BREAKDOWN"


def test_section_at_bar():
    spans = [("GROOVE_A", 0, 16), ("DROP", 16, 24), ("BUILDUP", 24, 32)]
    assert section_at_bar(spans, 0) == "GROOVE_A"
    assert section_at_bar(spans, 20) == "DROP"
    assert section_at_bar(spans, 31) == "BUILDUP"
    assert section_at_bar(spans, 99) == ""
    assert section_at_bar([], 5) == ""


def test_slice_score_clear_vs_harsh():
    good = slice_score(_clear_pitches(3), 2500.0, -12.0)
    bad = slice_score([0.5] * 12, 7500.0, -1.0)
    assert good > 0.55, good
    assert bad < 0.45, bad
    assert chroma_focus([0.5] * 12) < chroma_focus(_clear_pitches(3))
    assert harshness(7500.0, -1.0) > harshness(2500.0, -12.0)


def _entry(name, tid="t", seg="s0", start=0.0, dur=1.5, pitch=3, cat="phrase"):
    return {"name": name, "track_id": tid, "segment_id": seg, "start": start,
            "duration": dur, "pitch": pitch, "category": cat,
            "url": f"data/slices/{name}.opus"}


def _doc_with_vocal():
    segs = [_seg(f"s{i}", i * 1.0, 1.0, _clear_pitches(3)) for i in range(16)]
    return _doc(segs=segs, tatums=_tatums(16))


def test_long_buildup_slice_dropped_short_chop_kept():
    from scripts.curate_vocal_bank import section_spans
    doc = _doc_with_vocal()
    spans = section_spans(doc)
    # spans derive from real section_arcs; just require determinism here:
    keep_long, reason_long, _ = score_slice(
        _entry("a", dur=1.5), doc, [("BUILDUP", 0, 16)])
    assert not keep_long and reason_long.startswith("section:")
    keep_short, reason_short, _ = score_slice(
        _entry("b", dur=0.3), doc, [("BUILDUP", 0, 16)])
    assert keep_short, reason_short


def test_verse_sung_slice_kept():
    doc = _doc_with_vocal()
    keep, reason, detail = score_slice(_entry("a", dur=1.5), doc, [("GROOVE_A", 0, 16)])
    assert keep, (reason, detail)
    assert detail["score"] > 0.5


def test_missing_and_silent_dropped():
    doc = _doc_with_vocal()
    # bogus segment id AND start outside every segment -> nothing to score
    keep, reason, _ = score_slice(_entry("a", seg="nope", start=100.0),
                                  doc, [("GROOVE_A", 0, 16)])
    assert not keep and reason == "no_segment"
    keep2, reason2, _ = score_slice(_entry("b", dur=0.02), doc, [("GROOVE_A", 0, 16)])
    assert not keep2


def test_curate_quotas_and_dedupe():
    doc = _doc_with_vocal()
    docs = {"t": doc}
    import scripts.curate_vocal_bank as c
    orig = c.load_doc
    c.load_doc = lambda processed_dir, tid: docs.get(tid)
    try:
        pool = []
        for i in range(30):
            pool.append(_entry(f"e{i}", seg="s0", start=0.0, dur=1.5,
                               pitch=i % 12, cat="phrase"))
        pool.append(dict(pool[0]))  # exact dupe
        kept, report = c.curate(pool, None, min_score=0.0,
                                style_of={"t": "house"},
                                quotas={"phrase": 20, "chop": 8},
                                spans_for={"t": [("GROOVE_A", 0, 16)]})
        assert report["pool"] - report["kept"] >= 1  # dupe removed at least
        assert len(kept) <= 20
        pitches = {e["pitch"] for e in kept}
        assert len(pitches) >= 10  # chromatic coverage preserved
        assert all("vocal_quality" in e for e in kept)
    finally:
        c.load_doc = orig


def test_unknown_section_fails_open_as_verse():
    doc = _doc_with_vocal()
    keep_long, reason_long, _ = score_slice(_entry("a", dur=1.5), doc, [])
    assert keep_long, reason_long  # unmeasurable section never blocks a clear sung line
