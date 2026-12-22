"""scoring-v1: numerical comparison against the reviewed references.

`POLICY`, `accepted_references` and `compare` are ported from financial-agent-harness-lab
(scripts/score.py, commit 184f7e8, MIT licence). The policy values and matching order are unchanged;
`accepted_references` reads an `mh_references` row instead of a raw JSONL record ("reviewed" mode only).
"""

from .numerical_match import numeric_match, parse_answer, parse_reference

SCORING_POLICY = "scoring-v1"
POLICY = {
    "ratio_absolute_tolerance": "0.0005", "quantity_absolute_tolerance": "0.01",
    "ratio_max_display_rounding": "0.005", "typed_quantity_max_rounding": "0.5",
    "allow_opposite_signs": True, "allow_single_bare_percent_conversion": True,
    "allow_explicit_magnitude_conversion": True, "max_reference_rounding": "0.05",
}


def accepted_references(ref: dict) -> list[tuple[dict, object]]:
    """Reviewed-mode references for one `mh_references` row, as (entry, parsed) pairs.

    verified -> reviewed answer + alternatives; open -> alternatives only (may be empty: unscorable);
    mechanical_only -> the published answer.
    """
    status = ref["review_status"]
    if status == "mechanical_only":
        entries = [{"answer": str(ref["published_answer"]), "unit": None, "kind": "published"}]
    elif status in ("verified", "open"):
        entries = [{"answer": ref["reviewed_answer"], "unit": ref["reviewed_unit"], "kind": "primary"}] \
            if status == "verified" else []
        entries += [{"answer": a["answer"], "unit": a["unit"], "assumption": a.get("assumption"), "kind": "alternative"}
                    for a in (ref.get("alternatives") or [])]
    else:
        raise ValueError(f"No reviewed target for {ref['uid']} (status {status})")
    return [(entry, parse_reference(entry["answer"], entry["unit"])) for entry in entries]


def compare(answer, accepted) -> dict:
    """Score one answer against the accepted references: {correct, match, ...}."""
    if isinstance(answer, str) and answer.strip().upper() == "UNRESOLVED":
        return {"correct": False, "match": "abstained"}
    try:
        prediction = parse_answer(answer)
    except ValueError as exc:
        return {"correct": False, "match": "invalid", "reason": str(exc)}
    matches = []
    order = {"unqualified_reference": 1, "explicit_unit_conversion": 1, "percent_conversion": 3,
             "sign_ignored": 4, "rounding": 5, "display_rounding": 5}
    for pos, (entry, ref) in enumerate(accepted):
        for transformations in numeric_match(prediction, ref, POLICY):
            priority = max((order[change] for change in transformations), default=0)
            if entry["kind"] == "alternative":
                priority = max(priority, 2)
            matches.append((priority, len(transformations), pos, transformations, entry))
    if not matches:
        return {"correct": False, "match": "no_numeric_match"}
    _, _, _, changes, ref = min(matches, key=lambda match: match[:4])
    if ref["kind"] == "alternative":
        changes = ("alternative",) + changes
    return {"correct": True, "match": changes[0] if changes else "exact",
            "reference": ref, "transformations": list(changes)}
