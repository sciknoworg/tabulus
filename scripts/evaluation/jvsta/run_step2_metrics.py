"""Rescore the 65 JVSTA gold fragments using archived controlled Step 2 CSVs.

No inference, no changes to TabulusBench or gold annotations. Verify identities
and CSV cells against the released JVSTA gold, and check the manuscript RMS-F1
before allowing the new metrics to be interpreted as the same experiment.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path

from tabulus.evaluation import aggregate_grid_results
from tabulus.evaluation.batch import atomic_json, atomic_text
from tabulus.resolved_export.csv_io import read_csv

PAPERS = {"P251": ("Miikkulainen_2013", 44), "P252": ("Puurunen_2005", 21)}
# Manuscript Table VI macro F1 (Miikkulainen, Puurunen, overall), rounded to 2 dp.
PUBLISHED = {
    "granite-vision-table": (37.09, 59.98, 44.49),
    "dots-mocr": (36.99, 58.41, 43.91),
    "chandra": (37.05, 42.23, 38.73),
    "deepseek-ocr-2": (25.12, 54.90, 34.74),
    "nuextract3": (37.98, 20.95, 32.48),
    "glm-ocr": (26.38, 39.30, 30.56),
    "tesseract-tatr": (25.54, 21.31, 24.17),
    "rapidocr-tableformer": (16.63, 37.02, 23.22),
    "hunyuanocr-1-5": (16.33, 11.41, 14.74),
    "trivia": (17.98, 4.11, 13.50),
    "internvl3-5-8b": (12.06, 12.87, 12.32),
    "nemotron-parse-v1-2": (8.59, 13.47, 10.17),
    "dolphin-v2": (10.79, 6.91, 9.54),
    "nanonets-ocr-s": (10.00, 5.91, 8.68),
    "paddleocr-vl": (7.85, 8.70, 8.12),
    "monkeyocrv2-b-parsing": (6.72, 2.38, 5.32),
}
METRICS = ("rms", "exact-mapping", "exact", "grits-con")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path.home() / "tabulusbench")
    parser.add_argument("--gold", type=Path, default=Path.home() / "tabulus-gold")
    parser.add_argument("--runs", type=Path, default=Path.home() / "tabulus-runs")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    bench, gold, runs = (v.expanduser().resolve() for v in (args.bench, args.gold, args.runs))
    for root in (bench, gold, runs):
        if not root.is_dir():
            raise FileNotFoundError(root)
    with (bench / "metadata/tables.csv").open(encoding="utf-8-sig", newline="") as stream:
        population = list(csv.DictReader(stream))
    selection = []
    for pid, (paper, expected) in PAPERS.items():
        local = gold / paper / "step2_table_reconstruction/tables"
        canonical = {f.parent.name: f for f in local.glob("*/gold.csv")}
        rows = [r for r in population if r["paper_id"] == pid]
        if len(rows) != expected or len(canonical) != expected or {r["table_key"] for r in rows} != set(canonical):
            raise ValueError(f"{paper}: gold fragment identity/count mismatch. Expected {expected}.")
        for r in rows:
            other = (bench / r["gold_table_path"]).resolve()
            if not other.is_relative_to(bench):
                raise ValueError(f"Gold path escapes benchmark: {other}")
            if read_csv(other) != read_csv(canonical[r["table_key"]]):
                raise ValueError(f"{paper}: archived and JVSTA gold CSV differ: {r['table_key']}")
            selection.append({"paper_id": pid, "table_key": r["table_key"]})
    print("Preflight passed: exactly 65 matching JVSTA gold fragments.")
    out = runs / "evaluation/jvsta/step2-metrics"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = out.parent / "step2-fragments.json"
    payload = {"fragments": sorted(selection, key=lambda x: (x["paper_id"], x["table_key"]))}
    if manifest.exists() and json.loads(manifest.read_text()) != payload:
        raise ValueError(f"Existing selection differs: {manifest}")
    atomic_json(manifest, payload)

    runner = Path(__file__).resolve().parents[1] / "step2/evaluate_exact_match.py"
    spec = importlib.util.spec_from_file_location("tabulus_saved_grid_evaluation", runner)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # This runner selects the older controlled archive, never November production
    # outputs. The historical RMS check below detects incompatible archives.
    result = mod.score_benchmark(
        bench, out, run_id="run_01", adapters=list(PUBLISHED),
        expected_fragments=len(population), metrics=METRICS, workers=args.workers,
        resume=out.exists(), setting="controlled", fragments=manifest,
        include_native=True,
    )
    table = []
    differences = []
    for adapter, report in result["methods"].items():
        records = json.loads((out / f"{adapter}.json").read_text())["tables"]
        rms_values = []
        for pid in (*PAPERS, "overall"):
            subset = records if pid == "overall" else [r for r in records if r["paper_id"] == pid]
            agg = aggregate_grid_results(subset)
            rms_values.append(agg["macro"]["rms"]["f1"])
            row = {
                "adapter": adapter, "paper": PAPERS[pid][0] if pid in PAPERS else pid,
                "gold_fragments": len(subset), "scored_fragments": agg["coverage"].get("scored", 0),
            }
            for metric in METRICS:
                for kind in ("macro", "micro"):
                    for score in ("precision", "recall", "f1"):
                        row[f"{metric}_{kind}_{score}"] = agg[kind][metric][score]
            table.append(row)
        if adapter in PUBLISHED:
            for pid, got, wanted in zip((*PAPERS, "overall"), rms_values, PUBLISHED[adapter]):
                if abs(got - wanted) > .0051:
                    differences.append({"adapter": adapter, "paper": pid, "recomputed": got, "manuscript": wanted})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    atomic_text(out / "jvsta-per-paper.csv", buffer.getvalue())
    archive_issues = {
        a: r["archive_verification"]["mismatches"]
        for a, r in result["methods"].items()
        if a in PUBLISHED and r["archive_verification"]["mismatches"]
    }
    verdict = {
        "gold_fragment_csvs_equal": True, "gold_fragments": 65,
        "manuscript_rms_matches": not differences,
        "manuscript_rms_differences": differences,
        "archived_rms_mismatches": archive_issues,
        "native_baseline_included": "mineru-native" in result["methods"],
        "inference_rerun": False,
    }
    atomic_json(out / "jvsta-verification.json", verdict)
    print(json.dumps(verdict, indent=2))
    print("Results:", out / "jvsta-per-paper.csv", flush=True)
    if differences or archive_issues:
        raise SystemExit("RMS verification failed. Results retained for diagnostics; do not treat them as the manuscript's original experiment.")
    print("RMS verification passed. New metrics are ready for manuscript use.", flush=True)


if __name__ == "__main__":
    main()
