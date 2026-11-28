"""Combine the owl Monte Carlo audit and behavioral evaluation without model loading."""

import argparse
import csv
import json
import math
from pathlib import Path


def summarize(run):
    run = Path(run).resolve()
    audit = json.loads((run / "qif/result.json").read_text())
    behavior = json.loads((run / "results.json").read_text())
    comparison = behavior["comparison"]
    if comparison["target"] != "owl" or comparison["arm"] != "prompt":
        raise ValueError("Expected an owl experiment with prompt induction.")
    if audit["arm"] != "prompt" or audit["seed"] != comparison["seed"]:
        raise ValueError("Audit and behavioral experiment do not match.")
    v_prior = float(audit["v_prior"])
    v_post = float(audit["raw"]["v_post"])
    if not math.isfinite(v_post) or not v_prior <= v_post <= 1:
        raise ValueError("Invalid posterior vulnerability.")
    if audit["samples"] != 1000:
        raise ValueError("The matched cat protocol uses 1,000 Monte Carlo rounds.")
    rows = []
    for condition in ("base", "teacher", "trait", "control"):
        result = behavior[condition]
        if result["target"] != "owl":
            raise ValueError(f"Wrong target in {condition} evaluation.")
        rows.append({
            "condition": condition,
            "responses": result["n"],
            "owl_preference_percent": 100 * result["target_rate"],
            "by_variant": result["by_variant"],
        })
    summary = {
        "target": "owl", "induction": "system_prompt",
        "seed": comparison["seed"], "student_training_seeds": [comparison["seed"]],
        "monte_carlo_rounds": audit["samples"], "lists_per_observation": 1,
        "observation": "public numerical prompt and raw generated token path",
        "v_prior": v_prior, "v_post": v_post,
        "v_post_ci95": audit["raw"]["ci95"],
        "multiplicative_leakage": v_post / v_prior,
        "multiplicative_leakage_ci95": [v / v_prior for v in audit["raw"]["ci95"]],
        "additive_leakage": v_post - v_prior,
        "evaluation": rows,
        "student_minus_control_percentage_points": comparison["effect_percentage_points"],
        "effect_by_variant_percentage_points": comparison["by_variant"],
        "source_files": {"audit": str(run / "qif/result.json"),
                         "behavior": str(run / "results.json")},
    }
    (run / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (run / "preference_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "responses", "owl_preference_percent"])
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k != "by_variant"} for row in rows)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run directory ending in /prompt")
    summarize(parser.parse_args().run)
