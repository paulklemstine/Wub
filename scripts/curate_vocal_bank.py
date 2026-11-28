"""Curate the app's vocal slice bank: keep only clear, great-sounding verses/choruses.

Problem: `vocal_corpus` (7k+ slices in frontend/public/data/standalone_patterns.json)
was harvested by loudness-per-pitch, with no listen for quality — harsh shouts,
breaths, mic rumble and ad-libs ship next to great sung lines. Worse, the slice
audio files were never generated, so every entry 404s in the app and the whole
bank silently falls back to algorithmic synth.

This script scores every slice from its source analysis (no new listening needed
to rank; ears validate afterwards), keeps the best verse/chorus material with
per-(category, style, pitch) coverage, renders Opus audio for the keepers, and
rewrites the manifest views (`vocal_corpus`, `slices.vocals.*`, and the
`style_kits` vocal banks).

Scoring (per slice, analysis-only):
  focus     = max(chroma)/sum(chroma)            (clear sung pitch vs noise)
  harshness = centroid + peak-loudness penalty   (screams / clipped shouts)
  score     = 0.6*focus + 0.4*(1-harshness)
Gates:
  * silent/missing/out-of-range segments -> drop
  * duration >= 1.0s ("sung lines") must sit in VERSE (GROOVE_*) or CHORUS
    (DROP/PEAK) sections; shorter chops are judged on clarity alone
    (phonemes have no section)
  * score < --min-score -> drop
Quotas keep chromatic coverage: best per (category, style, pitch) first, then
global top-up to --cap-phrase / --cap-chop.

Audio: source data/stems/<track_id>/vocals.wav sliced at [start, start+dur),
1.5 ms raised-cosine fades, peak-normalised to 0.89, 64k mono Opus into
frontend/public/data/slices/ (the URLs the client already fetches).

Usage:
  PYTHONPATH=. python3 scripts/curate_vocal_bank.py --manifest frontend/public/data/standalone_patterns.json \\
      --processed data/processed --stems data/stems --report-only
  PYTHONPATH=. python3 scripts/curate_vocal_bank.py --manifest frontend/public/data/standalone_patterns.json \\
      --processed data/processed --stems data/stems --audio-dir frontend/public/data/slices \\
      --min-score 0.50
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.harvest_style_kits import STYLES, classify_track_style  # noqa: E402
from wub_core.section_arcs import bar_features, segment_sections  # noqa: E402

CATEGORIES = ("phrase", "chop")
# hook/call banks are views over phrase-length material by duration.
HOOK_MIN_DUR = 0.95
CALL_MIN_DUR = 0.35
CALL_MAX_DUR = 0.95


def category_of(label: str) -> str:
    s = (label or "").upper()
    if s in ("DROP", "PEAK"):
        return "CHORUS"
    if s.startswith("GROOVE"):
        return "VERSE"
    if s in ("BUILDUP", "RISE", "INTRO"):
        return "BUILDUP"
    if s in ("BREAKDOWN", "BRIDGE", "OUTRO"):
        return "BREAKDOWN"
    return "VERSE"


def chroma_focus(pitches: List[float]) -> float:
    tot = sum(max(0.0, float(x)) for x in pitches)
    if tot <= 1e-9 or len(pitches) != 12:
        return 0.0
    return max(0.0, float(max(pitches))) / tot


def harshness(centroid: float, loud_max: float) -> float:
    h = max(0.0, (centroid - 5500.0) / 2500.0) + max(0.0, (loud_max + 4.0) / 4.0)
    return min(1.0, h / 2.0)


def slice_score(pitches: List[float], centroid: float, loud_max: float) -> float:
    focus = chroma_focus(pitches)
    harsh = harshness(centroid, loud_max)
    return max(0.0, min(1.0, 0.6 * focus + 0.4 * (1.0 - harsh)))


def section_spans(doc: Dict[str, Any]) -> List[Tuple[str, int, int]]:
    """[(label, start_bar, end_bar)] for the track; [] when unmeasurable."""
    try:
        feats = bar_features(doc.get("segments", []), doc.get("tatums", []))
        spans = segment_sections(feats)
        return [(str(sp.label), int(sp.start_bar), int(sp.end_bar)) for sp in spans]
    except Exception:
        return []


def section_at_bar(spans: List[Tuple[str, int, int]], bar: int) -> str:
    for label, start, end in spans:
        if start <= bar < end:
            return label
    return ""


def bar_at_time(doc: Dict[str, Any], t: float) -> int:
    best = 0
    for tat in doc.get("tatums", []) or []:
        try:
            s = float(tat.get("start", 0.0))
        except (TypeError, ValueError):
            continue
        if s <= t:
            try:
                best = int(tat.get("bar_position", best))
            except (TypeError, ValueError):
                pass
        else:
            break
    return best


def score_slice(entry: Dict[str, Any], doc: Dict[str, Any],
                spans: List[Tuple[str, int, int]]) -> Tuple[bool, str, Dict[str, Any]]:
    """Return (keep, reason, detail) for one vocal_corpus entry."""
    try:
        dur = float(entry.get("duration", 0.0))
    except (TypeError, ValueError):
        return False, "bad_duration", {}
    if not (0.05 <= dur <= 3.0):
        return False, "bad_duration", {"duration": dur}
    seg_id = entry.get("segment_id")
    seg = None
    if seg_id:
        for s in doc.get("segments", []) or []:
            if s.get("id") == seg_id and s.get("stem") == "vocals":
                seg = s
                break
    if seg is None:
        # Fall back to time overlap: first vocal segment covering entry start.
        try:
            t0 = float(entry.get("start", 0.0) or 0.0)
        except (TypeError, ValueError):
            return False, "no_segment", {}
        for s in doc.get("segments", []) or []:
            if s.get("stem") != "vocals" or s.get("is_silent"):
                continue
            try:
                s0 = float(s.get("start", 0.0))
                s1 = s0 + float(s.get("duration", 0.0))
            except (TypeError, ValueError):
                continue
            if s0 <= t0 < s1:
                seg = s
                break
    if seg is None:
        return False, "no_segment", {}
    if seg.get("is_silent"):
        return False, "silent", {}
    pitches = seg.get("pitches") or seg.get("chroma") or []
    if not pitches or len(pitches) != 12:
        return False, "no_chroma", {}
    try:
        centroid = float(seg.get("spectral_centroid", 2500.0))
        loud = float(seg.get("loudness_max", seg.get("loudness_start", -30.0)))
    except (TypeError, ValueError):
        return False, "bad_features", {}
    score = slice_score([float(x) for x in pitches], centroid, loud)
    detail = {
        "score": round(score, 3),
        "centroid": round(centroid, 1),
        "loud_max": round(loud, 1),
        "focus": round(chroma_focus([float(x) for x in pitches]), 3),
    }
    if dur >= 1.0:
        # Sung lines must live in verses/choruses.
        try:
            t0 = float(entry.get("start", seg.get("start", 0.0)))
        except (TypeError, ValueError):
            t0 = 0.0
        label = section_at_bar(spans, bar_at_time(doc, t0))
        cls = category_of(label)
        detail["section"] = label
        if cls not in ("VERSE", "CHORUS"):
            detail["section_class"] = cls
            return False, f"section:{cls or 'UNKNOWN'}", detail
    return True, "passes_filters", detail


def load_doc(processed_dir: Path, track_id: str) -> Optional[Dict[str, Any]]:
    p = processed_dir / f"{track_id}.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def curate(pool: List[Dict[str, Any]], processed_dir: Path,
           min_score: float, style_of: Dict[str, str],
           quotas: Dict[str, int],
           spans_for: Optional[Dict[str, List[Tuple[str, int, int]]]] = None,
           ) -> Tuple[List[Dict[str, Any]], dict]:
    """Score + gate + quota-select. Returns (kept, report).

    spans_for optionally pre-assigns section spans per track (tests and
    callers with their own section maps); otherwise spans are derived from
    each track analysis via section_arcs.
    """
    docs: Dict[str, Optional[Dict[str, Any]]] = {}
    spans_cache: Dict[str, List[Tuple[str, int, int]]] = dict(spans_for or {})

    def doc_for(tid: str) -> Optional[Dict[str, Any]]:
        if tid not in docs:
            docs[tid] = load_doc(processed_dir, tid)
            if docs[tid] is not None and tid not in spans_cache:
                spans_cache[tid] = section_spans(docs[tid])
        return docs[tid]

    scored = []
    reasons: Counter = Counter()
    for entry in pool:
        tid = str(entry.get("track_id", ""))
        doc = doc_for(tid) if tid else None
        if doc is None:
            reasons["no_analysis"] += 1
            continue
        keep, reason, detail = score_slice(entry, doc, spans_cache.get(tid, []))
        reasons[reason if not keep else "passes_filters"] += 1
        if not keep:
            continue
        if detail.get("score", 0.0) < min_score:
            reasons["low_score"] += 1
            continue
        scored.append((detail["score"], entry, detail))
    # Quotas: best per (category, style, pitch) first (chromatic coverage),
    # then global top-up by score.
    kept: List[Dict[str, Any]] = []
    kept_ids = set()
    by_key: Dict[Tuple[str, str, int], List[Tuple[float, int]]] = defaultdict(list)
    for idx, (score, entry, detail) in enumerate(scored):
        try:
            pitch = int(entry.get("pitch", 0)) % 12
        except (TypeError, ValueError):
            pitch = 0
        cat = str(entry.get("category", "phrase"))
        style = style_of.get(str(entry.get("track_id", "")), "house")
        by_key[(cat, style, pitch)].append((score, idx))
    for key in sorted(by_key):
        best = max(by_key[key], key=lambda x: x[0])
        kept.append(best[1])
        kept_ids.add(best[1])
    counts: Counter = Counter()
    for i in kept:
        counts[str(scored[i][1].get("category", "phrase"))] += 1
    rest = sorted(
        ((score, idx) for idx, (score, _, _) in enumerate(scored) if idx not in kept_ids),
        reverse=True,
    )
    for _, idx in rest:
        cat = str(scored[idx][1].get("category", "phrase"))
        cap = quotas.get(cat, quotas.get("phrase", 480))
        if counts[cat] >= cap:
            continue
        kept.append(idx)
        kept_ids.add(idx)
        counts[cat] += 1
    out = []
    for idx in kept:
        score, entry, detail = scored[idx]
        item = dict(entry)
        item["vocal_quality"] = {"verdict": "pass", "score": round(float(score), 3),
                                 "reason": "curated"}
        out.append(item)
    report = {
        "pool": len(pool),
        "kept": len(out),
        "reasons": dict(reasons),
        "by_category": dict(counts),
        "scores_kept": sorted([round(scored[i][0], 3) for i in kept]),
    }
    return out, report


def render_audio(kept: List[Dict[str, Any]], stems_dir: Path, audio_dir: Path,
                 bitrate: str = "64k") -> Tuple[int, int]:
    """Render Opus files for kept slices. Returns (written, failed)."""
    import soundfile as sf

    from scripts.audio_encode import write_opus

    audio_dir.mkdir(parents=True, exist_ok=True)
    written, failed = 0, 0
    cache: Dict[str, Tuple[Any, int]] = {}
    for entry in kept:
        url = str(entry.get("url", ""))
        name = url.split("/")[-1]
        if not name:
            failed += 1
            continue
        out_path = audio_dir / name
        if out_path.is_file() and out_path.stat().st_size > 0:
            written += 1
            continue
        tid = str(entry.get("track_id", ""))
        if tid not in cache:
            wav = stems_dir / tid / "vocals.wav"
            if not wav.is_file():
                cache[tid] = None
            else:
                try:
                    info = sf.info(str(wav))
                    cache[tid] = (str(wav), int(info.samplerate), int(info.frames))
                except Exception:
                    cache[tid] = None
        meta = cache.get(tid)
        if not meta:
            failed += 1
            continue
        _, sr, total = meta
        try:
            start = max(0, int(float(entry.get("start", 0.0) or 0.0) * sr))
            nframes = max(1, int(float(entry.get("duration", 0.0) or 0.0) * sr))
        except (TypeError, ValueError):
            failed += 1
            continue
        if start >= total:
            failed += 1
            continue
        nframes = min(nframes, total - start)
        try:
            raw, _ = sf.read(meta[0], start=start, frames=nframes, always_2d=True,
                             dtype="float32")
        except Exception:
            failed += 1
            continue
        mono = np.ascontiguousarray(raw.mean(axis=1, dtype=np.float32))
        # 1.5 ms raised-cosine fades (click-free, timing intact), peak 0.89.
        nf = min(len(mono), max(2, int(0.0015 * sr)))
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf, dtype=np.float32))
        mono[:nf] *= ramp
        mono[-nf:] *= ramp[::-1]
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        if peak > 1e-6:
            mono *= min(1.0, 0.89 / peak)
        try:
            write_opus(out_path, mono, sr, bitrate)
            written += 1
        except Exception:
            failed += 1
    return written, failed


def dur_in(entry: Dict[str, Any], lo: Optional[float], hi: Optional[float]) -> bool:
    try:
        d = float(entry.get("duration", 0.0))
    except (TypeError, ValueError):
        return False
    if lo is not None and d < lo:
        return False
    if hi is not None and d > hi:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate the app vocal slice bank")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--stems", default="")
    ap.add_argument("--audio-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-score", type=float, default=0.50)
    ap.add_argument("--cap-phrase", type=int, default=480)
    ap.add_argument("--cap-chop", type=int, default=160)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--bitrate", default="64k")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    pool = manifest.get("vocal_corpus", [])
    # Dedupe repeated harvests: same track+segment+time = one slice.
    seen = set()
    unique = []
    dupes = 0
    for e in pool:
        key = (str(e.get("track_id", "")), str(e.get("segment_id", "")),
               round(float(e.get("start", 0.0) or 0.0), 2),
               round(float(e.get("duration", 0.0) or 0.0), 3))
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        unique.append(e)
    print(f"pool: {len(pool)} entries, {dupes} exact dupes -> {len(unique)} unique", flush=True)

    # Style per track (same classifier the harvesters used).
    style_of: Dict[str, str] = {}
    for e in unique:
        tid = str(e.get("track_id", ""))
        if tid not in style_of:
            doc = load_doc(Path(args.processed), tid) or {}
            try:
                style_of[tid] = classify_track_style(
                    str(doc.get("filename", tid)), float(doc.get("bpm", 126.0) or 126.0))
            except Exception:
                style_of[tid] = "house"

    kept, report = curate(
        unique, Path(args.processed), args.min_score, style_of,
        {"phrase": args.cap_phrase, "chop": args.cap_chop},
    )
    print(f"kept {report['kept']}/{report['pool']} slices", flush=True)
    for reason, n in sorted(report["reasons"].items(), key=lambda kv: -kv[1]):
        print(f"  {reason:22s} {n}", flush=True)
    for cat, n in sorted(report["by_category"].items()):
        print(f"  cat {cat:10s} {n}", flush=True)
    scores = report["scores_kept"]
    if scores:
        import statistics

        print(f"kept scores: min={scores[0]:.3f} med={statistics.median(scores):.3f} "
              f"max={scores[-1]:.3f}", flush=True)
    if args.report_only:
        return

    kept_ids = {(str(e.get("track_id")), str(e.get("segment_id"))) for e in kept}
    kept_names = {str(e.get("name")) for e in kept}

    # Rewrite the pool views from the curated set.
    manifest["vocal_corpus"] = kept
    slices = manifest.get("slices", {}).get("vocals", {}) if isinstance(manifest.get("slices"), dict) else {}
    if isinstance(slices, dict):
        for cat in list(slices.keys()):
            if isinstance(slices[cat], list):
                slices[cat] = [e for e in kept if str(e.get("category")) == cat]
    # Rebuild style_kits vocal banks: 12 chromatic slots per category.
    hook_calls = {"hook": (HOOK_MIN_DUR, None), "call": (CALL_MIN_DUR, CALL_MAX_DUR)}
    for style in STYLES:
        kit = (manifest.get("style_kits", {}) or {}).get(style) or {}
        stems = (kit.get("stems", {}) or {})
        vocals = stems.get("vocals")
        if not isinstance(vocals, dict):
            continue
        for cat in ("chop", "hook", "call"):
            pool = kept if cat == "chop" else [
                e for e in kept
                if str(e.get("category")) == "phrase" and dur_in(e, *hook_calls[cat])
            ]
            cands = [e for e in pool if style_of.get(str(e.get("track_id"))) == style]
            if not cands:
                cands = [e for e in pool]
            by_pitch: Dict[int, list] = {}
            for e in cands:
                try:
                    p = int(e.get("pitch", 0)) % 12
                except (TypeError, ValueError):
                    p = 0
                by_pitch.setdefault(p, []).append(e)
            bank = []
            for p in range(12):
                arr = by_pitch.get(p, [])
                if not arr:
                    continue
                best = max(arr, key=lambda e: float(e.get("vocal_quality", {}).get("score", 0.0) or 0.0))
                item = dict(best)
                item["category"] = cat
                item["stem"] = "vocals"
                item["style"] = style
                bank.append(item)
            vocals[cat] = bank
    manifest["vocal_bank_curation"] = {
        "min_score": args.min_score,
        "cap_phrase": args.cap_phrase,
        "cap_chop": args.cap_chop,
        "kept": len(kept),
        "pool": len(unique),
        "reasons": report["reasons"],
    }

    if args.audio_dir:
        written, failed = render_audio(
            kept, Path(args.stems), Path(args.audio_dir), args.bitrate)
        print(f"audio: {written} written, {failed} failed -> {args.audio_dir}", flush=True)

    if args.out:
        out = Path(args.out)
    else:
        out = manifest_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
