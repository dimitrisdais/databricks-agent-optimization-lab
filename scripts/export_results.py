"""Export a finished campaign from MLflow into a small, publishable results package. No model calls, no scoring.

Reads saved artifacts only: Run 0 (notebook 03), the campaign's arm runs (06), Validation reports (07), the
prepare run's memory snapshot (05) and, optionally, the Prompt Registry (08).

Run locally (Python 3.10+; authentication from your Databricks CLI profile):
    pip install "mlflow-skinny[databricks]==3.19.0" pyyaml
    DATABRICKS_CONFIG_PROFILE=DEFAULT python scripts/export_results.py --experiment-id <id> --campaign-id <job run id>

Writes <out>/summary.csv, candidates.csv, proposals.csv, run_manifest.json and prompts/*.txt.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab import campaign  # noqa: E402
from lab.config import load_config  # noqa: E402
from lab.prompt_registry import sha  # noqa: E402

STATUSES = ("verified", "open", "mechanical_only")


def load(mlflow, run_id, path, default=None):
    try:
        return mlflow.artifacts.load_dict(f"runs:/{run_id}/{path}")
    except Exception:
        return default


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="seconds") if ms else None


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def registry_index(prompt_name, aliases):
    """sha256 -> {version, aliases, label} from the Prompt Registry (empty if unavailable). Aliases are looked up
    by name because search results do not include them: `start` plus one per run label, as set by notebook 08."""
    if not prompt_name:
        return {}
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_registry_uri("databricks-uc")
    client, out, by_version = MlflowClient(), {}, {}
    try:
        for v in client.search_prompt_versions(prompt_name):
            entry = {"version": int(v.version), "aliases": [], "label": v.tags.get("label", "")}
            out[v.tags.get("sha256")] = by_version[entry["version"]] = entry
        for alias in aliases:
            try:
                by_version[int(client.get_prompt_version_by_alias(prompt_name, alias).version)]["aliases"].append(alias)
            except Exception:
                pass
    except Exception as exc:
        print("Prompt Registry not read:", exc)
    for entry in out.values():
        entry["aliases"] = ",".join(entry["aliases"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--campaign-id", required=True, help="campaign_id tag = the campaign job's run id")
    ap.add_argument("--prompt-name", default=None, help="<catalog>.<schema>.<name>; default from config")
    ap.add_argument("--out", default=None, help="default results/campaign_<campaign id>")
    args = ap.parse_args()

    import mlflow
    mlflow.set_tracking_uri("databricks")
    cfg = load_config(ROOT)
    camp = campaign.resolve_start(mlflow, mlflow.get_experiment(args.experiment_id).name, cfg["campaign"])
    prompt_name = args.prompt_name or f"{cfg['catalog']}.{cfg['schema']}.{cfg['campaign']['prompt_name']}"
    out = Path(args.out or ROOT / "results" / f"campaign_{args.campaign_id}")
    (out / "prompts").mkdir(parents=True, exist_ok=True)

    runs = mlflow.search_runs([args.experiment_id], filter_string=f"tags.campaign_id = '{args.campaign_id}'",
                              order_by=["attributes.start_time ASC"], output_format="list")
    arms = [r for r in runs if r.data.tags.get("role") == "arm" and r.data.tags.get("valid") == "true"]
    reports = [r for r in runs if r.data.tags.get("role") == "evaluate" and r.data.tags.get("valid") == "true"]
    prepare = next((r for r in runs if r.data.tags.get("role") == "prepare"), None)
    run0 = mlflow.get_run(camp["start_run_id"])
    registry = registry_index(prompt_name, ["start", "run0"] + [r.data.tags["label"].lower() for r in arms])

    # --- candidates: every fully evaluated candidate of Run 0 and of each arm (not deduplicated) ---------------
    sources = [("run0", "", "", camp["start_run_id"], camp["start_train_table_run_id"])]
    sources += [(r.data.tags["label"], r.data.tags.get("arm", ""), r.data.tags.get("seed", ""), r.info.run_id,
                 r.info.run_id) for r in arms]
    candidates, texts, selected = [], {}, {}
    for label, arm, seed, cand_run, table_run in sources:
        cands = load(mlflow, cand_run, "gepa_candidates.json")
        table = load(mlflow, table_run, "train_table.json", {})
        rows = {t["candidate"]: t for t in table.get("table", [])}
        n_train = sum(v for v in table.get("counts", {}).values())
        n_verified = len(cands["train_uids"])
        for c in cands["candidates"]:
            t, key = rows.get(c["index"], {}), sha(c["instructions"])
            texts[key] = c["instructions"]
            if c["index"] == cands["best_idx"]:
                selected[label] = (c["index"], key, t.get("all_train"), n_train, t.get("verified"))
            reg = registry.get(key, {})
            candidates.append({
                "run": label, "arm": arm, "seed": seed, "candidate": f"c{c['index']}",
                "parents": ";".join(f"c{p}" for p in (c.get("parents") or []) if p is not None),
                "sha256_12": key[:12], "chars": len(c["instructions"]),
                "discovered_at_metric_call": c.get("discovered_at_metric_call"),
                "gepa_verified_correct": round(c["train_score"] * n_verified), "gepa_verified_n": n_verified,
                "train_correct": t.get("all_train"), "train_n": n_train or None,
                "selected_by_gepa": c["index"] == cands["best_idx"],
                "registry_version": reg.get("version"), "registry_label": reg.get("label")})
    write_csv(out / "candidates.csv", candidates)

    # --- proposals: every reflection proposal with its sample outcome (Run 0 from the prepare snapshot) --------
    proposals = []
    snap = load(mlflow, prepare.info.run_id, "memory_snapshot.json", {}) if prepare else {}
    record_sets = [("run0", snap.get("records", []))]
    record_sets += [(r.data.tags["label"], load(mlflow, r.info.run_id, "proposal_records.json", {}).get("records", []))
                    for r in arms]
    for label, records in record_sets:
        for rec in records:
            proposals.append({
                "run": label, "record_id": rec.get("record_id"), "iteration": rec.get("iteration"),
                "parent": f"c{rec['parent_index']}" if rec.get("parent_index") is not None else "",
                "parent_chars": rec.get("parent_chars"), "proposal_sha256_12": (rec.get("proposal_sha") or "")[:12],
                "proposal_chars": rec.get("proposal_chars"), "sample_parent": rec.get("sample_parent"),
                "sample_proposal": rec.get("sample_proposal"), "outcome": rec.get("outcome"),
                "candidate": f"c{rec['candidate_index']}" if rec.get("candidate_index") is not None else "",
                "gepa_verified_correct": rec.get("full_correct"), "gepa_verified_n": rec.get("n_full"),
                "change_summary": rec.get("change_summary") or ""})
    write_csv(out / "proposals.csv", proposals)

    # --- summary: the prompts evaluated on Validation in the campaign (fresh final scores) ---------------------
    val = {}
    for rep_run in reports:
        for p in load(mlflow, rep_run.info.run_id, "campaign_validation.json", {}).get("programs", []):
            val[p["program"]] = p
    start_idx = int(camp["start_candidate"])
    r0 = load(mlflow, camp["start_train_table_run_id"], "train_table.json", {})
    r0_rows, r0_n = {t["candidate"]: t for t in r0.get("table", [])}, sum(r0.get("counts", {}).values())
    r0_texts = {c["index"]: c["instructions"]
                for c in load(mlflow, camp["start_run_id"], "gepa_candidates.json")["candidates"]}
    summary_src = [("c0", "start", "", "", "run0:c0", sha(r0_texts[0]), r0_rows[0]["all_train"], r0_n,
                    r0_rows[0]["verified"]),
                   (f"c{start_idx}", "run0_selected", "", "", f"run0:c{start_idx}", sha(r0_texts[start_idx]),
                    r0_rows[start_idx]["all_train"], r0_n, r0_rows[start_idx]["verified"])]
    for r in arms:
        label = r.data.tags["label"]
        idx, key, train, n, verified = selected[label]
        summary_src.append((label, "arm_selected", r.data.tags.get("arm", ""), r.data.tags.get("seed", ""),
                            f"{label}:c{idx}", key, train, n, verified))
    summary = []
    for name, role, arm, seed, source, key, train, n, verified in summary_src:
        p, reg = val.get(name, {}), registry.get(key, {})
        (out / "prompts" / f"{name}.txt").write_text(texts.get(key) or r0_texts[int(source.split(':c')[1])],
                                                    encoding="utf-8", newline="")
        summary.append({
            "prompt": name, "role": role, "arm": arm, "seed": seed, "source": source, "sha256_12": key[:12],
            "chars": len(texts.get(key) or ""), "train_correct": train, "train_n": n,
            "train_verified_correct": verified,
            "val_correct": sum(p.get(f"{s}_correct") or 0 for s in STATUSES) if p else None,
            "val_n": sum(p.get(f"{s}_n") or 0 for s in STATUSES) if p else None,
            **{f"val_{s}_{k}": p.get(f"{s}_{k}") for s in STATUSES for k in ("correct", "n")},
            "val_fixed_vs_c0": (p.get("vs_c0") or {}).get("fixed"), "val_broken_vs_c0": (p.get("vs_c0") or {}).get("broken"),
            f"val_fixed_vs_c{start_idx}": (p.get(f"vs_c{start_idx}") or {}).get("fixed"),
            f"val_broken_vs_c{start_idx}": (p.get(f"vs_c{start_idx}") or {}).get("broken"),
            "registry_version": reg.get("version"), "registry_aliases": reg.get("aliases"),
            "registry_label": reg.get("label"), "prompt_file": f"prompts/{name}.txt"})
    write_csv(out / "summary.csv", summary)

    # --- manifest: provenance, settings, model use ------------------------------------------------------------
    def run_info(r):
        m, stats = r.data.metrics, load(mlflow, r.info.run_id, "model_call_stats.json", {})
        keys = ("total_metric_calls", "n_candidates", "n_proposals", "n_accepted", "n_rejected_sample",
                "n_proposal_failed", "reflection_calls", "reflection_truncated", "solver_calls", "solver_truncated",
                "solver_prompt_tokens", "solver_completion_tokens", "reflection_prompt_tokens",
                "reflection_completion_tokens", "memory_calls", "gepa_minutes")
        return {"label": r.data.tags.get("label") or r.info.run_name, "mlflow_run_id": r.info.run_id,
                "start_utc": iso(r.info.start_time), "end_utc": iso(r.info.end_time),
                "params": {k: r.data.params.get(k) for k in ("arm", "seed", "generalisation", "compactness", "memory",
                                                              "max_metric_calls", "reflection_max_tokens",
                                                              "reflection_minibatch_size", "template_sha256")
                           if r.data.params.get(k) is not None},
                "metrics": {k: m[k] for k in keys if k in m},
                "model_calls": stats.get("stats"), "failed_calls": len(stats.get("failures") or [])}

    p0 = arms[0].data.params if arms else {}
    manifest = {
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "campaign_id": args.campaign_id,
        "dataset": {k: cfg["dataset"][k] for k in ("hf_repo", "hf_revision", "version", "files")},
        "scoring_policy": p0.get("scoring_policy"),
        "solver_endpoint": p0.get("solver_endpoint"), "reflection_endpoint": p0.get("reflection_endpoint"),
        "solver_max_tokens": p0.get("solver_max_tokens"), "temperature": 0.0,
        "packages": {k.removeprefix("version_"): v for k, v in p0.items() if k.startswith("version_")},
        "start": {**{k: camp[k] for k in ("start_run_id", "start_train_table_run_id", "start_candidate",
                                          "start_sha256")},
                  "run0_params": {k: run0.data.params.get(k) for k in ("max_metric_calls", "reflection_minibatch_size",
                                                                       "gepa_seed", "solver_endpoint",
                                                                       "reflection_endpoint")},
                  "run0_reflection_max_tokens": cfg["optimisation"]["reflection_max_tokens"]},
        "campaign_settings": {k: cfg["campaign"][k] for k in ("reflection_max_tokens", "min_proposal_chars",
                                                              "memory_max_records", "arms")},
        "runs": [run_info(r) for r in [prepare, *arms, *reports] if r],
        "prompt_registry": prompt_name if registry else None,
        "notes": [
            "train_correct: one run on all Train questions; for c0 and the Run 0 selected prompt from Run 0's Train "
            "table, for arm prompts from that arm's own Train table. The same prompt scores differently in different "
            "runs (e.g. each arm's c0 is the common starting prompt).",
            "gepa_verified_correct: GEPA's own score on the verified Train questions, the basis of its selection.",
            "val_*: one fresh run per prompt on all Validation questions in the campaign's evaluate tasks; "
            "Validation never fed optimisation, selection or memory.",
            "registry_version: version in the original workspace's Prompt Registry (historical reference)."],
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="")
    print(f"Wrote {out}: {len(summary)} prompts, {len(candidates)} candidates, {len(proposals)} proposals")


if __name__ == "__main__":
    main()
