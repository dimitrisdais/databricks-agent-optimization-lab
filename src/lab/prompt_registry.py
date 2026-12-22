"""MLflow Prompt Registry (Unity Catalog): one registered prompt, one version per distinct instruction text.

- Versions are numbered by MLflow (1, 2, 3, ...) in registration order: Run 0 first, then the campaign arms in run order.
- Version description (commit message, shown in the version list, immutable): a short label of what changed,
  followed by the Train and Validation scores, e.g. "Generalises rounding rules · Train 46/60 (77%) · Val 37/60 (62%)".
- Version tags (structured, editable): scores, arm, seed, candidate, parent, chars, sha, campaign, MLflow run.
- Labels come from `describe`: one short model call per batch of new prompts, given the diff against the parent
  prompt (or the prompt itself if it has none) and, where available, the change summary from the research memory.
  The arm task labels its candidates when they are created; `register` labels whatever is still unlabelled.

Pure Python apart from the `mlflow` module passed in; `complete(prompt) -> str` is any LLM call.
"""

import hashlib
import json

from .research_memory import diff_text

MAX_WORDS = 10

DESCRIBE_PROMPT = f"""Below are versions of the instructions of a financial question-answering assistant. Each version is shown as a diff against the version it was derived from, or in full if it has no parent. Some include a note on the intended change.
For each version, write a label of at most {MAX_WORDS} words saying what the version changes (or, without a parent, what the instructions mainly do). Lead with the most important change in how the assistant should answer (a rule or step added, removed, merged or generalised, or the instructions shortened); mention formatting, renaming or reordering only if nothing else changed. Use general terms: no question details, numbers, quotes or judgements.
Return only a JSON list of objects with the keys "id" and "label", one per version, in the same order."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def describe_prompt(items: list[dict]) -> str:
    """items: {id, text, parent (text or None), intent (str or None)}."""
    parts = [DESCRIBE_PROMPT]
    for it in items:
        head = f"### Version {it['id']} ({len(it['text']):,} characters"
        if it.get("parent") is not None:
            body = f"{head}, parent {len(it['parent']):,})\n```diff\n{diff_text(it['parent'], it['text'])}\n```"
        else:
            text = it["text"] if len(it["text"]) <= 2500 else it["text"][:2500] + "\n[... truncated]"
            body = f"{head}, no parent)\n```\n{text}\n```"
        if it.get("intent"):
            body += f"\nIntended change: {it['intent']}"
        parts.append(body)
    return "\n\n".join(parts)


def parse_labels(text: str, ids: list[str]) -> dict[str, str]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"No JSON list in label output: {text[:300]!r}")
    out = {}
    for d in json.loads(text[start:end + 1]):
        if isinstance(d, dict) and "id" in d and "label" in d:
            words = str(d["label"]).strip().rstrip(".").split()
            out[str(d["id"]).strip()] = " ".join(words[:MAX_WORDS])
    return {i: out[i] for i in ids if out.get(i)}


def describe(complete, items: list[dict], batch: int = 8) -> tuple[dict[str, str], list[str]]:
    """Labels for items (see describe_prompt). Returns (labels by id, errors); a failed batch is skipped."""
    labels, errors = {}, []
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        try:
            labels.update(parse_labels(complete(describe_prompt(chunk)), [it["id"] for it in chunk]))
        except Exception as e:  # labels are optional; never fail the caller
            errors.append(f"{type(e).__name__}: {e}"[:500])
    return labels, errors


def score_text(n, total) -> str:
    return "–" if n is None or not total else f"{n}/{total} ({round(100 * n / total)}%)"


def commit_message(label: str | None, train: tuple | None, val: tuple | None) -> str:
    return " · ".join([label or "Unlabelled prompt version", f"Train {score_text(*(train or (None, None)))}",
                       f"Val {score_text(*(val or (None, None)))}"])


# --- collecting prompts and scores from MLflow ------------------------------------------------------------------

def _load(mlflow, run_id, path):
    try:
        return mlflow.artifacts.load_dict(f"runs:/{run_id}/{path}")
    except Exception:
        return None


def _train_total(counts: dict) -> int:
    return int(sum(v for v in counts.values() if isinstance(v, (int, float))))


def _entries_for_run(mlflow, label, cand_run, table_run, campaign_id, intents, arm="", seed=""):
    cands = _load(mlflow, cand_run, "gepa_candidates.json")
    table = _load(mlflow, table_run, "train_table.json") or {}
    labels = (_load(mlflow, cand_run, "candidate_labels.json") or {}).get("labels", {})
    total = _train_total(table.get("counts", {}))
    train = {t["candidate"]: t.get("all_train") for t in table.get("table", [])}
    texts = {c["index"]: c["instructions"] for c in cands["candidates"]}
    out = []
    for c in cands["candidates"]:
        parents = [p for p in (c.get("parents") or []) if p is not None]
        parent = texts.get(parents[0]) if parents else None
        key = sha(c["instructions"])
        out.append({"sha": key, "text": c["instructions"], "source": f"{label}:c{c['index']}", "arm": arm,
                    "seed": seed, "candidate": c["index"], "parent_sha": sha(parent) if parent else "",
                    "parent_text": parent, "selected": c["index"] == cands.get("best_idx"),
                    "train": (train.get(c["index"]), total) if train.get(c["index"]) is not None else None,
                    "label": labels.get(str(c["index"])), "intent": c.get("intent") or intents.get(key),
                    "campaign_id": campaign_id, "mlflow_run_id": cand_run})
    return out


def collect(mlflow, experiment_id: str, campaign_id: str, camp_cfg: dict, include_run0: bool = True) -> list[dict]:
    """Distinct prompts of Run 0 (optional) and of the campaign's valid arms, in run order, with Train and
    Validation scores. Later occurrences of the same text are merged into the first (`seen_in`)."""
    runs = mlflow.search_runs([experiment_id], filter_string=f"tags.campaign_id = '{campaign_id}'",
                              order_by=["attributes.start_time ASC"], output_format="list")
    intents = {}
    for r in runs:
        if r.data.tags.get("role") == "prepare":
            for rec in (_load(mlflow, r.info.run_id, "memory_snapshot.json") or {}).get("records", []):
                if rec.get("proposal_sha") and rec.get("change_summary"):
                    intents[rec["proposal_sha"]] = rec["change_summary"]
        if r.data.tags.get("role") == "arm" and r.data.tags.get("valid") == "true":
            for rec in (_load(mlflow, r.info.run_id, "proposal_records.json") or {}).get("records", []):
                if rec.get("proposal_sha") and rec.get("change_summary"):
                    intents.setdefault(rec["proposal_sha"], rec["change_summary"])

    entries = []
    if include_run0:
        entries += _entries_for_run(mlflow, "run0", camp_cfg["start_run_id"], camp_cfg["start_train_table_run_id"],
                                    "run0", intents, arm="run0", seed="0")
    for r in runs:
        tags = r.data.tags
        if tags.get("role") == "arm" and tags.get("valid") == "true":
            entries += _entries_for_run(mlflow, tags["label"], r.info.run_id, r.info.run_id, campaign_id, intents,
                                        arm=tags.get("arm", ""), seed=tags.get("seed", ""))

    val = {}
    for r in runs:  # latest valid Validation report covers all campaign prompts evaluated so far
        if r.data.tags.get("role") == "evaluate" and r.data.tags.get("valid") == "true":
            rep = _load(mlflow, r.info.run_id, "campaign_validation.json") or {}
            for p in rep.get("programs", []):
                n = sum(p.get(k) or 0 for k in p if k.endswith("_correct"))
                total = sum(p.get(k) or 0 for k in p if k.endswith("_n"))
                val[p["sha"]] = (n, total)

    distinct = {}
    for e in entries:
        first = distinct.setdefault(e["sha"], {**e, "seen_in": [], "selected_in": []})
        first["seen_in"].append(e["source"])
        if e["selected"]:
            first["selected_in"].append(e["source"].split(":")[0])
        first["label"] = first["label"] or e["label"]
        first["intent"] = first["intent"] or e["intent"]
        first["train"] = first["train"] or e["train"]
    for e in distinct.values():
        e["val"] = val.get(e["sha"][:12])
    return list(distinct.values())


def label_missing(entries: list[dict], complete, batch: int = 8) -> list[str]:
    todo = [{"id": e["sha"][:12], "text": e["text"], "parent": e["parent_text"], "intent": e["intent"]}
            for e in entries if not e.get("label")]
    labels, errors = describe(complete, todo, batch) if todo else ({}, [])
    for e in entries:
        e["label"] = e.get("label") or labels.get(e["sha"][:12])
    return errors


# --- registering --------------------------------------------------------------------------------------------------

def _alias(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower())


def register(mlflow, client, prompt_name: str, entries: list[dict], start_alias_sources=("run0:c0",),
             experiment_id: str | None = None) -> list[dict]:
    """Registers entries not yet in the registry (matched by sha tag); adds a missing Validation tag to existing
    versions; sets aliases: `start` for the starting prompt and one per arm label for its selected prompt."""
    try:
        existing = {v.tags.get("sha256"): v for v in client.search_prompt_versions(prompt_name)}
    except Exception:
        existing = {}
    results = []
    for e in entries:
        tags = {"sha256": e["sha"], "source": e["source"], "seen_in": ",".join(e["seen_in"])[:250],
                "selected_in": ",".join(e["selected_in"]), "arm": str(e["arm"]), "seed": str(e["seed"]),
                "candidate": str(e["candidate"]), "parent_sha256": e["parent_sha"], "chars": str(len(e["text"])),
                "campaign_id": str(e["campaign_id"]), "mlflow_run_id": e["mlflow_run_id"],
                "train": score_text(*(e["train"] or (None, None))), "val": score_text(*(e["val"] or (None, None))),
                "label": e.get("label") or ""}
        if e["sha"] in existing:
            v = existing[e["sha"]]
            if e["val"] and v.tags.get("val") in (None, "–"):
                client.set_prompt_version_tag(prompt_name, v.version, "val", tags["val"])
            results.append({"version": v.version, "source": e["source"], "status": "existing"})
            version = v.version
        else:
            pv = mlflow.genai.register_prompt(name=prompt_name, template=e["text"],
                                              commit_message=commit_message(e.get("label"), e["train"], e["val"]),
                                              tags=tags)
            results.append({"version": pv.version, "source": e["source"], "status": "registered",
                            "description": pv.commit_message})
            version = pv.version
        aliases = (["start"] if e["source"] in start_alias_sources else []) + [_alias(s) for s in e["selected_in"]]
        for a in aliases:
            mlflow.genai.set_prompt_alias(prompt_name, alias=a, version=version)
        results[-1]["aliases"] = aliases
    if experiment_id and entries:
        link_to_experiment(client, prompt_name, str(experiment_id))
    return results


def link_to_experiment(client, prompt_name: str, experiment_id: str) -> None:
    """Shows the prompt in the experiment's Prompts tab. MLflow sets this tag itself only from a background thread
    that a short job can end before it runs, so we set it explicitly (same ",id1,id2," format MLflow uses)."""
    tags = getattr(client.get_prompt(prompt_name), "tags", None) or {}
    ids = [i for i in tags.get("_mlflow_experiment_ids", "").split(",") if i]
    if experiment_id not in ids:
        client.set_prompt_tag(prompt_name, "_mlflow_experiment_ids", "," + ",".join(ids + [experiment_id]) + ",")
