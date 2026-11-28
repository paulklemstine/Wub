"""Hard vocal-quality gate for the kit bank: verses and choruses only, sung clean.

Problem it fixes: kit building (`build_kit_corpus`) and bank selection
(`select_kit_bank`) score phrases on energy/novelty/section coverage and
never listen to the vocals. Loud ad-libs, breaths, mic-rumble and harsh
shouts therefore ship in the app next to great sung verses. Ears scores
exist but are a *soft* remix prior, not a shipping gate.

This script is the hard gate. It runs on any kit manifest (ideally the
cluster-bank manifest, BEFORE `select_kit_bank` applies style caps, so the
caps pick from already-good kits) and drops:
  1. vocal-bearing phrases outside VERSE (GROOVE_*) / CHORUS (DROP, PEAK)
     sections -- instrumental phrases anywhere are untouched;
  2. vocal phrases that fail the sung-clarity bar (below).

Scoring is analysis-only (no audio decode): per-phrase vocals-stem segments
from data/processed/<track_id>.json over the phrase time range.
  * sung_coverage = non-silent vocal seconds / phrase seconds (gate >= --min-coverage)
  * chroma focus  = duration-weighted mean(max(chroma)/sum(chroma)) -- clear
    sung notes concentrate one pitch class; shouts/breaths/noise spread out
  * pitch stability = duration-weighted fraction of segments whose argmax
    pitch class equals the phrase mode (sung lines hold; ad-libs wander)
  * harshness = bright/hot penalty from mean spectral centroid and peak
    loudness (screams, clipped shouts)
  score = 0.45*focus + 0.25*stability + 0.15*min(1, coverage) + 0.15*(1-harshness)
  gate: score >= --min-score (default set from the measured bank distribution;
  see --report-only output)

Phrase is "vocal-bearing" when the manifest's vocals stem rms_db > --vocal-rms-db
(default -60). Kits left with fewer than --min-phrases phrases are dropped
(same floor as select_kit_bank). Tracks whose analysis JSON is missing are
kept and counted (fail-open) unless --strict is passed.

Usage:
  PYTHONPATH=. python3 scripts/filter_vocal_quality.py \
      --manifest /tmp/wubtrain/arc8_stage/kits_cluster/kit_manifest.json \
      --processed /mnt/e/Wub/data/processed \
      --out /tmp/wubtrain/arc8_stage/kits_vocal/kit_manifest.json
  # measure first, ship later:
  PYTHONPATH=. python3 scripts/filter_vocal_quality.py --manifest ... --processed ... --report-only
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERSE_PREFIX = "GROOVE"
CHORUS_SECTIONS = {"DROP", "PEAK"}


def section_class(section: str) -> str:
    s = (section or "").upper()
    if s.startswith(VERSE_PREFIX):
        return "VERSE"
    if s in CHORUS_SECTIONS:
        return "CHORUS"
    return "OTHER"


def _chroma_focus(pitches: List[float]) -> float:
    tot = sum(max(0.0, float(x)) for x in pitches)
    if tot <= 1e-9 or len(pitches) != 12:
        return 0.0
    return max(0.0, float(max(pitches))) / tot


def _phrase_vocal_stats(
    segments: List[dict], start: float, end: float
) -> Optional[Dict[str, float]]:
    """Aggregate vocal-segment evidence over [start, end). None if no vocal."""
    if end <= start:
        return None
    tot_dur = 0.0
    focus_num = 0.0
    pitch_votes: Counter = Counter()
    pitch_dur = 0.0
    cent_num = 0.0
    loud_peak = float("-inf")
    for sg in segments:
        if sg.get("stem") != "vocals":
            continue
        try:
            s0 = float(sg.get("start", 0.0))
            dur = float(sg.get("duration", 0.0))
        except (TypeError, ValueError):
            continue
        overlap = min(s0 + dur, end) - max(s0, start)
        if overlap <= 0:
            continue
        if sg.get("is_silent"):
            continue
        pitches = sg.get("pitches") or sg.get("chroma") or []
        if not pitches or len(pitches) != 12:
            continue
        try:
            centroid = float(sg.get("spectral_centroid", 2500.0))
            loud = float(sg.get("loudness_max", sg.get("loudness_start", -30.0)))
        except (TypeError, ValueError):
            continue
        tot_dur += overlap
        focus_num += _chroma_focus(pitches) * overlap
        argmax = int(max(range(12), key=lambda i: float(pitches[i])))
        pitch_votes[argmax] += overlap
        pitch_dur += overlap
        cent_num += centroid * overlap
        loud_peak = max(loud_peak, loud)
    if tot_dur <= 0:
        return None
    span = end - start
    coverage = tot_dur / span
    focus = focus_num / tot_dur
    mode_share = (max(pitch_votes.values()) / pitch_dur) if pitch_dur > 0 else 0.0
    centroid = cent_num / tot_dur
    harsh = max(0.0, (centroid - 5500.0) / 2500.0) + max(0.0, (loud_peak + 4.0) / 4.0)
    harsh = min(1.0, harsh / 2.0)
    score = (
        0.45 * focus
        + 0.25 * mode_share
        + 0.15 * min(1.0, coverage)
        + 0.15 * (1.0 - harsh)
    )
    return {
        "coverage": coverage,
        "focus": focus,
        "stability": mode_share,
        "centroid": centroid,
        "loud_peak": loud_peak if math.isfinite(loud_peak) else -99.0,
        "harshness": harsh,
        "score": max(0.0, min(1.0, score)),
    }


def score_phrase(
    phrase: dict,
    segments: Optional[List[dict]],
    min_presence: float = 0.20,
    min_coverage: float = 0.35,
    min_score: float = 0.50,
    extra_sections: Tuple[str, ...] = (),
) -> Tuple[bool, str, Dict[str, Any]]:
    """Decide a phrase. Presence is sung coverage, not stem RMS.

    All shipped phrases have non-silent vocal stems by construction
    (build_kit_corpus rejects silent stems), so an RMS floor cannot tell a
    featured vocal from bleed/reverb tails. Presence is measured from the
    analysis instead: fraction of the phrase covered by non-silent vocal
    segments.
      coverage < min_presence          -> instrumental (no verdict, kept)
      min_presence <= coverage < min_coverage -> fragment/ad-lib (dropped)
      coverage >= min_coverage         -> vocal-bearing: section gate, then score gate
    """
    section = str(phrase.get("section", "GROOVE_A"))
    try:
        start = float(phrase.get("start_sec", 0.0))
        end = float(phrase.get("end_sec", 0.0))
    except (TypeError, ValueError):
        return False, "bad_time", {}
    if segments is None:
        return True, "no_analysis_kept", {"section": section}
    stats = _phrase_vocal_stats(segments, start, end)
    if stats is None or stats["coverage"] < min_presence:
        return True, "instrumental", {"section": section}
    cls = section_class(section)
    allowed = {"VERSE", "CHORUS"} | {s.upper() for s in extra_sections}
    if cls not in allowed:
        return False, f"section:{cls}", {**stats, "section": section}
    if stats["coverage"] < min_coverage:
        return False, "low_coverage", {**stats, "section": section}
    if stats["score"] < min_score:
        return False, "low_score", {**stats, "section": section}
    return True, "pass", {**stats, "section": section}


def load_segments(processed_dir: Path, track_id: str) -> Optional[List[dict]]:
    p = processed_dir / f"{track_id}.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except Exception:
        return None
    segs = doc.get("segments")
    return segs if isinstance(segs, list) else None


def filter_manifest(
    manifest: dict,
    processed_dir: Path,
    min_presence: float = 0.20,
    min_coverage: float = 0.35,
    min_score: float = 0.50,
    extra_sections: Tuple[str, ...] = (),
    min_phrases: int = 4,
    strict: bool = False,
    annotate: bool = False,
) -> Tuple[dict, dict]:
    """Drop failing vocal phrases (and sub-floor kits). Returns (manifest, report).

    With annotate=True nothing is dropped: every vocal-bearing phrase gets a
    ``vocal_quality`` sidecar (``{"verdict": "pass"|"drop", "reason": ...,
    "score": ...}``) and instrumental phrases are untouched, so the player
    can enforce the gate at runtime without invalidating derived sidecars.
    """
    report: Dict[str, Any] = {
        "kits_in": 0,
        "kits_out": 0,
        "kits_dropped": 0,
        "phrases_in": 0,
        "phrases_kept": 0,
        "reasons": Counter(),
        "scores_kept": [],
        "scores_dropped": [],
    }
    seg_cache: Dict[str, Optional[List[dict]]] = {}
    out_kits = []
    for kit in manifest.get("kits", []):
        report["kits_in"] += 1
        tid = str(kit.get("track_id", ""))
        if tid not in seg_cache:
            seg_cache[tid] = load_segments(processed_dir, tid)
        segments = seg_cache[tid]
        kept = []
        for phrase in kit.get("phrases", []):
            report["phrases_in"] += 1
            keep, reason, detail = score_phrase(
                phrase, segments, min_presence, min_coverage, min_score, extra_sections
            )
            if segments is None and strict and reason == "no_analysis_kept":
                keep, reason = False, "no_analysis_strict"
            report["reasons"][reason] += 1
            if "score" in detail:
                (report["scores_kept"] if keep else report["scores_dropped"]).append(
                    round(float(detail["score"]), 3)
                )
            if annotate:
                out_phrase = dict(phrase)
                if "coverage" in detail:
                    # Vocal-bearing: stamp the verdict; instrumentals stay clean.
                    out_phrase["vocal_quality"] = {
                        "verdict": "pass" if keep else "drop",
                        "reason": reason,
                        **({"score": round(float(detail["score"]), 3)} if "score" in detail else {}),
                        "coverage": round(float(detail["coverage"]), 3),
                    }
                kept.append(out_phrase)
            elif keep:
                kept.append(phrase)
        if annotate or len(kept) >= min_phrases:
            out_kits.append({**kit, "phrases": kept})
            report["kits_out"] += 1
        else:
            report["kits_dropped"] += 1
    report["phrases_kept"] = sum(len(k.get("phrases", [])) for k in out_kits)
    report["reasons"] = dict(report["reasons"])
    out = {**manifest, "kits": out_kits}
    out["vocal_filter"] = {
        "min_presence": min_presence,
        "min_coverage": min_coverage,
        "min_score": min_score,
        "extra_sections": list(extra_sections),
        "min_phrases": min_phrases,
        "strict": strict,
        "annotate": annotate,
    }
    return out, report


def print_report(report: dict) -> None:
    print(f"kits: {report['kits_in']} -> {report['kits_out']} "
          f"(dropped {report['kits_dropped']})", flush=True)
    print(f"phrases: {report['phrases_in']} -> {report['phrases_kept']}", flush=True)
    print("reasons:", flush=True)
    for reason, n in sorted(report["reasons"].items(), key=lambda kv: -kv[1]):
        print(f"  {reason:22s} {n}", flush=True)
    for key in ("scores_kept", "scores_dropped"):
        vals = sorted(report[key])
        if vals:
            import statistics

            print(f"{key}: n={len(vals)} min={vals[0]:.3f} "
                  f"med={statistics.median(vals):.3f} max={vals[-1]:.3f}", flush=True)
        else:
            print(f"{key}: n=0", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard vocal-quality gate for kit banks")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--min-presence", type=float, default=0.20,
                    help="sung-coverage fraction below which a phrase counts as "
                    "instrumental (kept, no verdict)")
    ap.add_argument("--min-coverage", type=float, default=0.35)
    ap.add_argument("--min-score", type=float, default=0.50)
    ap.add_argument("--extra-sections", default="")
    ap.add_argument("--min-phrases", type=int, default=4)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="score everything, print the report, write nothing")
    ap.add_argument("--annotate", action="store_true",
                    help="keep every phrase/kit; stamp vocal-bearing phrases with a "
                    "vocal_quality verdict sidecar instead of dropping. Safe to run "
                    "in place on the shipped manifest: purely additive, no audio "
                    "touched, derived sidecars stay valid.")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    extra = tuple(s.strip() for s in args.extra_sections.split(",") if s.strip())
    out, report = filter_manifest(
        manifest, Path(args.processed), args.min_presence, args.min_coverage,
        args.min_score, extra, args.min_phrases, args.strict,
        annotate=args.annotate,
    )
    print_report(report)
    if args.report_only:
        return
    if not args.out:
        raise SystemExit("--out is required unless --report-only is given")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators match the shipped manifest style (see select_kit_bank:
    # separators=(",", ":")) so annotate-only runs keep the diff reviewable.
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {out_path} ({len(out.get('kits', []))} kits)", flush=True)


if __name__ == "__main__":
    main()
