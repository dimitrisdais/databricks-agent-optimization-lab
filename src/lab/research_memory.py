"""Research memory for GEPA reflection: what was tried, and what happened.

Records are built deterministically from GEPA's own log messages (parent, sample scores, outcome, full Train score)
and prompt texts (hashes, lengths). Only the one-line "what changed" summary comes from a model call. No Validation
data, no answers and no per-question details are stored.

Pure Python (no dspy/spark imports) so it can be tested locally.
"""

import difflib
import hashlib
import json
import logging
import re
from datetime import datetime, timezone

TABLE_SCHEMA = """campaign_id string, snapshot_id string, arm string, seed int, source string, record_id string,
iteration int, parent_index int, parent_sha string, parent_chars int, parent_correct int, proposal_sha string,
proposal_chars int, sample_parent double, sample_proposal double, outcome string, full_correct int, n_full int,
candidate_index int, change_summary string, mlflow_run_id string, created_at timestamp"""
FIELDS = [f.split()[0] for f in TABLE_SCHEMA.replace("\n", " ").split(", ")]

_ITER = re.compile(r"Iteration (\d+): (.*)", re.S)
_LOG_LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ \w+ [\w.]+: ", re.M)


def sha(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()


class EventTracker:
    """Turns GEPA log messages into one event per iteration. Fed live (logging handler) or from a saved log."""

    def __init__(self):
        self.iterations: dict[int, dict] = {}
        self.current: int | None = None

    def feed(self, message: str):
        m = _ITER.match(message.strip())
        if not m:
            return
        it, rest = int(m.group(1)), m.group(2)
        ev = self.iterations.setdefault(it, {"iteration": it, "outcome": None})
        self.current = it
        if x := re.match(r"Selected program (\d+) score: ([\d.eE+-]+)", rest):
            ev["parent_index"], ev["parent_score"] = int(x.group(1)), float(x.group(2))
        elif rest.startswith("All subsample scores perfect"):
            ev["outcome"] = "skipped_perfect"
        elif x := re.match(r"Proposed new text for (\S+):[ ]?(.*)", rest, re.S):
            ev["proposal"] = x.group(2)
        elif rest.startswith("Exception during reflection/proposal"):
            ev["outcome"] = "proposal_failed"
            ev["error"] = rest[:300]
        elif x := re.match(r"New subsample score (\d+(?:\.\d+)?) is not better than old score (\d+(?:\.\d+)?)", rest):
            ev["sample_proposal"], ev["sample_parent"] = float(x.group(1)), float(x.group(2))
            ev["outcome"] = "rejected_sample"
        elif x := re.match(r"New subsample score (\d+(?:\.\d+)?) is better than old score (\d+(?:\.\d+)?)", rest):
            ev["sample_proposal"], ev["sample_parent"] = float(x.group(1)), float(x.group(2))
            ev["outcome"] = "passed_sample"
        elif x := re.match(r"Full valset score for new program: ([\d.eE+-]+)", rest):
            ev["full_score"] = float(x.group(1))
        elif x := re.match(r"New program candidate index: (\d+)", rest):
            ev["candidate_index"] = int(x.group(1))
            ev["outcome"] = "accepted" if "proposal" in ev else "merge_accepted"


class TrackerHandler(logging.Handler):
    """Attach to the `dspy.teleprompt.gepa` logger to feed an EventTracker live."""

    def __init__(self, tracker: EventTracker):
        super().__init__(level=logging.INFO)
        self.tracker = tracker

    def emit(self, record):
        try:
            self.tracker.feed(record.getMessage())
        except Exception:  # never break GEPA because of bookkeeping
            pass


def parse_log(text: str) -> EventTracker:
    """Parse a saved gepa_iterations.log (one timestamped entry per message; messages may span lines)."""
    tracker = EventTracker()
    starts = [m.end() for m in _LOG_LINE.finditer(text)]
    ends = [m.start() for m in _LOG_LINE.finditer(text)][1:] + [len(text)]
    for s, e in zip(starts, ends):
        tracker.feed(text[s:e].rstrip("\n"))
    return tracker


def _count(score, n):
    return None if score is None else int(round(score * n))


def record_from_event(ev: dict, parent_text: str, proposal_text: str | None, n_full: int, source: str,
                      record_id: str) -> dict:
    return {"source": source, "record_id": record_id, "iteration": ev["iteration"],
            "parent_index": ev.get("parent_index"), "parent_sha": sha(parent_text), "parent_chars": len(parent_text),
            "parent_correct": _count(ev.get("parent_score"), n_full),
            "proposal_sha": sha(proposal_text) if proposal_text is not None else None,
            "proposal_chars": len(proposal_text) if proposal_text is not None else None,
            "sample_parent": ev.get("sample_parent"), "sample_proposal": ev.get("sample_proposal"),
            "outcome": ev.get("outcome") or "unknown", "full_correct": _count(ev.get("full_score"), n_full),
            "n_full": n_full, "candidate_index": ev.get("candidate_index"), "change_summary": None}


def records_from_log(tracker: EventTracker, candidate_texts: list[str], n_full: int, source: str) -> list[dict]:
    """Seed records from a finished GEPA run: one per reflective proposal (merges and skips are not proposals)."""
    records = []
    for it in sorted(tracker.iterations):
        ev = tracker.iterations[it]
        if "proposal" not in ev and ev.get("outcome") != "proposal_failed":
            continue
        parent = candidate_texts[ev["parent_index"]]
        records.append(record_from_event(ev, parent, ev.get("proposal"), n_full, source, f"{source}-it{it}"))
    return records


def diff_text(parent: str, proposal: str, max_chars: int = 2500) -> str:
    lines = difflib.unified_diff(parent.splitlines(), (proposal or "").splitlines(), "parent", "proposal",
                                 lineterm="", n=0)
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + "\n[... diff truncated]"


SUMMARY_PROMPT = """Below are proposed edits to the instructions of a financial question-answering assistant. Each edit is a unified diff against the instructions it was derived from.
For each edit, describe in at most two sentences what it changed (which rules or sections were added, removed or rewritten), in general terms. Do not judge whether the edit is good, and do not quote numbers from it.
Return only a JSON list of objects with the keys "id" and "summary", one per edit, in the same order."""


def summary_prompt(items: list[dict]) -> str:
    """items: {id, parent, proposal}."""
    parts = [SUMMARY_PROMPT]
    for item in items:
        parts.append(f"### Edit {item['id']} (from {len(item['parent']):,} to {len(item['proposal'] or ''):,} "
                     f"characters)\n```diff\n{diff_text(item['parent'], item['proposal'])}\n```")
    return "\n\n".join(parts)


def parse_summaries(text: str, ids: list[str]) -> dict[str, str]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"No JSON list in summary output: {text[:300]!r}")
    data = json.loads(text[start:end + 1])
    out = {str(d["id"]).strip(): str(d["summary"]).strip() for d in data if isinstance(d, dict)}
    missing = [i for i in ids if i not in out]
    if missing:
        raise ValueError(f"Summaries missing for {missing}")
    return {i: out[i] for i in ids}


def _outcome_text(r: dict) -> str:
    sample = ""
    if r.get("sample_proposal") is not None:
        sample = f"{r['sample_proposal']:g} vs {r['sample_parent']:g} correct on the sample"
    outcome = r.get("outcome")
    if outcome == "accepted":
        full = (f"; full Train {r['full_correct']}/{r['n_full']} vs parent {r['parent_correct']}/{r['n_full']}"
                if r.get("full_correct") is not None else "")
        return f"passed the sample ({sample}){full}; resulting prompt {r['proposal_chars']:,} characters."
    if outcome == "passed_sample":
        return f"passed the sample ({sample}); full Train evaluation not finished."
    if outcome == "rejected_sample":
        return f"rejected on the sample ({sample})."
    if outcome == "proposal_failed":
        return "proposal failed (output cut off or empty); not evaluated."
    return "outcome unknown."


def render(records: list[dict], current_sha: str) -> str:
    lines = []
    for r in records:
        relation = ""
        if r.get("proposal_sha") == current_sha:
            relation = " This change produced the current instructions."
        elif r.get("parent_sha") == current_sha:
            relation = " Tried on the current instructions."
        parent = (f"{r['parent_chars']:,}-character instructions ({r['parent_correct']}/{r['n_full']} on full Train)"
                  if r.get("parent_correct") is not None else f"{r['parent_chars']:,}-character instructions")
        summary = r.get("change_summary") or "(no summary)"
        lines.append(f"- [{r['record_id']}] Change to {parent}: {summary}{relation}\n  Result: {_outcome_text(r)}")
    return "\n".join(lines)


def select(records: list[dict], current_sha: str, max_records: int) -> list[dict]:
    """Records about the current instructions first (most recent first), then the most recent others."""
    ordered = list(reversed(records))  # records are kept in chronological order
    related = [r for r in ordered if current_sha in (r.get("parent_sha"), r.get("proposal_sha"))]
    others = [r for r in ordered if r not in related]
    return (related + others)[:max_records]


class SessionMemory:
    """Frozen seed records plus this session's own proposals. Outcomes come from the live EventTracker."""

    def __init__(self, seed_records: list[dict], tracker: EventTracker, header: str, max_records: int,
                 n_full: int, label: str, summarise=None):
        self.seed = [dict(r) for r in seed_records]
        self.session: list[dict] = []
        self.tracker, self.header, self.max_records = tracker, header.strip(), max_records
        self.n_full, self.label, self.summarise = n_full, label, summarise
        self.summary_errors: list[str] = []

    def sync(self):
        for r in self.session:
            ev = self.tracker.iterations.get(r["iteration"], {})
            for key in ("sample_parent", "sample_proposal", "candidate_index"):
                if ev.get(key) is not None:
                    r[key] = ev[key]
            if ev.get("full_score") is not None:
                r["full_correct"] = _count(ev["full_score"], self.n_full)
            if r["outcome"] != "proposal_failed" and ev.get("outcome"):
                r["outcome"] = ev["outcome"]

    def add_proposal(self, parent_text: str, proposal_text: str | None, failed: str | None):
        it = self.tracker.current
        ev = dict(self.tracker.iterations.get(it, {"iteration": it}))
        ev["outcome"] = "proposal_failed" if failed else "pending"
        record = record_from_event(ev, parent_text, proposal_text, self.n_full, "session", f"{self.label}-it{it}")
        if not failed and self.summarise:
            try:
                record["change_summary"] = self.summarise([{"id": record["record_id"], "parent": parent_text,
                                                            "proposal": proposal_text}])[record["record_id"]]
            except Exception as exc:
                self.summary_errors.append(f"{record['record_id']}: {type(exc).__name__}: {str(exc)[:200]}")
        elif failed:
            record["change_summary"] = f"Proposal not usable ({failed})."
        self.session.append(record)
        return record

    def block(self, current_text: str) -> tuple[str, list[str]]:
        self.sync()
        chosen = select(self.seed + self.session, sha(current_text), self.max_records)
        chosen.sort(key=lambda r: (r["source"] != "run0", r["iteration"]))  # show in chronological order
        text = self.header + "\n```\n" + (render(chosen, sha(current_text)) or "(no records)") + "\n```"
        return text, [r["record_id"] for r in chosen]


def to_rows(records: list[dict], **common) -> list[dict]:
    now = datetime.now(timezone.utc)
    rows = []
    for r in records:
        row = {k: None for k in FIELDS}
        row.update({k: v for k, v in r.items() if k in row})
        row.update(common)
        row["created_at"] = now
        for k in ("sample_parent", "sample_proposal"):
            row[k] = None if row[k] is None else float(row[k])
        rows.append(row)
    return rows
