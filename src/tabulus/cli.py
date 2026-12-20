from __future__ import annotations

import logging

import argparse
import os
from pathlib import Path

from tabulus import __version__
from tabulus.bibliography import DEFAULT_GROBID_TIMEOUT_SECONDS
from tabulus.bibliography.pipeline import extract_bibliography_artifact
from tabulus.evaluation import (
    DEFAULT_NUMBER_THRESHOLD,
    DEFAULT_TEXT_THRESHOLD,
    SUPPORTED_TABLE_RECONSTRUCTION_METRICS,
    evaluate_bibliography,
    evaluate_reference_matching,
    evaluate_reference_resolution,
    evaluate_reference_table_classification,
    evaluate_table_localization,
    evaluate_table_reconstruction,
    evaluate_step7_physical,
)
from tabulus.mineru.backends import (
    HYBRID_BACKEND,
    PIPELINE_BACKEND,
    resolve_backend,
)
from tabulus.mineru.runner import run_mineru
from tabulus.crop_inputs import resolve_crop_inputs
from tabulus.pdf_inputs import resolve_pdf_inputs
from tabulus.reconstruction_inputs import resolve_reconstruction_inputs
from tabulus.run_layout import step3_output_dir_for_reconstruction
from tabulus.reference_tables import (
    REFERENCE_TABLE_CLASSIFICATION_NAME,
    classify_reconstruction_tables,
)
from tabulus.reference_matching import match_selected_reference_tables
from tabulus.reference_resolution import resolve_reference_artifact
from tabulus.reference_resolution.pipeline import discover_reference_match_artifacts
from tabulus.resolved_export import export_resolved_csvs
from tabulus.resolved_export.structural_llm import OpenAICompatibleStructurePlanner
from tabulus.table_crops import export_mineru_table_crops
from tabulus.table_ocr import (
    create_table_ocr_adapter,
    list_table_ocr_adapters,
    run_table_ocr_batch,
)

DEFAULT_PROFILER = "mineru"
SUPPORTED_PROFILERS = (DEFAULT_PROFILER,)

def prompt_for_backend() -> str:
    """Prompt the user to choose a MinerU profiling backend."""

    print("Select PDF profiling backend:")
    print()
    print("  1. pipeline       CPU-compatible [default]")
    print("  2. hybrid-engine  GPU-accelerated")
    print()

    choice = input("Backend [1]: ").strip().lower()

    if choice in {"", "1", "pipeline"}:
        return PIPELINE_BACKEND

    if choice in {"2", "hybrid-engine", "hybrid"}:
        return HYBRID_BACKEND

    raise ValueError(
        f"Invalid backend selection: {choice!r}. "
        "Choose 1/pipeline or 2/hybrid-engine."
    )


def select_backend(requested_backend: str | None = None) -> str:
    """
    Select and validate the profiling backend.

    If hybrid-engine is requested but the GPU requirements are not met,
    explain the reason and fall back to pipeline.
    """

    requested = requested_backend or prompt_for_backend()

    resolved, capability = resolve_backend(requested)

    if requested == HYBRID_BACKEND and resolved == PIPELINE_BACKEND:
        reason = (
            capability.reason
            if capability is not None
            else "GPU requirements were not met."
        )

        print()
        print("hybrid-engine is unavailable:")
        print(f"  {reason}")
        print()
        print("Falling back to pipeline.")

    elif requested == HYBRID_BACKEND and capability is not None:
        print()
        print("GPU backend available:")
        print(f"  Device: {capability.device_name}")
        print(f"  VRAM: {capability.vram_gb:.1f} GB")
        print(
            "  Compute capability: "
            f"{capability.compute_capability[0]}."
            f"{capability.compute_capability[1]}"
        )

    return resolved

def default_profile_output_root(
    pdf_path: Path,
    *,
    profiler: str,
    backend: str,
) -> Path:
    """Return the default output root for a profiling backend."""

    pdf_path = Path(pdf_path).resolve()

    return (
        pdf_path.parent
        / "tabulus-output"
        / profiler
        / backend
    )

def default_table_crops_output_root(pdf_path: Path) -> Path:
    """Return the default normalized table-crop handoff directory."""

    pdf_path = Path(pdf_path).resolve()

    return (
        pdf_path.parent
        / "tabulus-output"
        / "table-crops"
        / pdf_path.stem
    )


def default_table_reconstruction_output_root(
    crop_root: Path,
    *,
    adapter_name: str,
) -> Path:
    """Return the default reconstruction output directory for one adapter."""

    return Path(crop_root) / "reconstructions" / adapter_name


def default_reference_table_classification_output(
    reconstruction_dir: Path,
) -> Path:
    """Return the canonical Step 3 classification manifest path.

    TabulusBench reconstruction paths map to the separate Step 3 controlled
    or production tree. Other layouts retain the historical colocated default.
    """

    reconstruction_dir = Path(reconstruction_dir)

    step3_dir = step3_output_dir_for_reconstruction(
        reconstruction_dir
    )

    if step3_dir is None:
        return (
            reconstruction_dir
            / REFERENCE_TABLE_CLASSIFICATION_NAME
        )

    return (
        step3_dir
        / REFERENCE_TABLE_CLASSIFICATION_NAME
    )

def _resolve_reference_match_paths(
    *,
    explicit_paths: list[Path] | None,
    search_root: Path | None,
    paper_name: str | None,
) -> tuple[Path, ...]:
    """Resolve Stage 5 inputs for one Stage 6 paper-level run.

    Callers must choose exactly one input mode:

    * one or more explicit ``reference_matches.json`` paths; or
    * paper-level discovery using a search root plus paper name.
    """

    explicit = tuple(
        Path(path).expanduser()
        for path in (
            explicit_paths
            or []
        )
    )

    has_discovery_root = (
        search_root is not None
    )
    has_paper_name = bool(
        str(
            paper_name
            or ""
        ).strip()
    )

    if explicit:
        if (
            has_discovery_root
            or has_paper_name
        ):
            raise ValueError(
                "Use either explicit --reference-matches "
                "arguments OR paper-level discovery with "
                "--reference-matches-root and --paper, "
                "not both."
            )

        return explicit

    if (
        has_discovery_root
        != has_paper_name
    ):
        raise ValueError(
            "Paper-level Stage 5 discovery requires both "
            "--reference-matches-root and --paper."
        )

    if (
        has_discovery_root
        and has_paper_name
    ):
        return discover_reference_match_artifacts(
            Path(search_root),
            str(paper_name).strip(),
        )

    raise ValueError(
        "Stage 6 requires either at least one "
        "--reference-matches artifact or paper-level "
        "discovery using --reference-matches-root "
        "together with --paper."
    )


def _required_environment_value(
    variable_name: str,
) -> str:
    value = os.environ.get(
        variable_name,
        "",
    ).strip()

    if not value:
        raise ValueError(
            f"Required environment variable "
            f"{variable_name!r} is not set."
        )

    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tabulus",
        description="Scientific PDF table extraction and enrichment pipeline.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
    )

    profile = subparsers.add_parser(
        "profile",
        help="Profile a scientific PDF.",
    )

    profile_input = profile.add_mutually_exclusive_group(required=True)

    profile_input.add_argument(
        "--pdf",
        type=Path,
        help="Process one PDF file.",
    )

    profile_input.add_argument(
        "--folder",
        type=Path,
        help=(
            "Process all PDF files directly inside this folder. "
            "Discovery is non-recursive and sorted by filename."
        ),
    )

    profile_input.add_argument(
        "--pdf-list",
        dest="pdf_list",
        type=Path,
        help=(
            "Process PDF paths listed in a UTF-8 text file, one path per "
            "line. Blank lines and lines beginning with # are ignored; "
            "relative paths are resolved relative to the list file."
        ),
    )

    profile.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Profiling output root. If omitted, Tabulus writes to "
            "<PDF directory>/tabulus-output/<profiler>/<backend>/."
        ),
    )

    profile.add_argument(
        "--profiler",
        choices=SUPPORTED_PROFILERS,
        default=DEFAULT_PROFILER,
        help="PDF profiling tool. Currently supported: mineru.",
    )

    profile.add_argument(
        "--backend",
        choices=[
            PIPELINE_BACKEND,
            HYBRID_BACKEND,
        ],
        default=None,
        help=(
            "MinerU backend. If omitted, Tabulus prompts interactively. "
            "pipeline is CPU-compatible; hybrid-engine requires a suitable GPU."
        ),
    )

    profile.add_argument(
        "--method",
        choices=["auto", "txt", "ocr"],
        default="auto",
        help="MinerU parsing method.",
    )

    profile.add_argument(
        "--effort",
        choices=["medium", "high"],
        default="high",
        help="Processing effort for hybrid-engine.",
    )

    profile.add_argument(
        "--table-crops-out",
        type=Path,
        default=None,
        help=(
            "Normalized table-crop handoff directory. For one PDF this is "
            "the exact output directory. For multiple PDFs it is treated as "
            "a parent directory and each paper writes to <out>/<PDF stem>/. "
            "If omitted, Tabulus uses the default per-paper output."
        ),
    )

    profile.add_argument(
        "--no-export-table-crops",
        dest="export_table_crops",
        action="store_false",
        help=(
            "Skip automatic export of MinerU-detected tables into the "
            "normalized Tabulus table-crop handoff."
        ),
    )

    profile.set_defaults(export_table_crops=True)

    export_table_crops = subparsers.add_parser(
        "export-table-crops",
        help="Export MinerU table crops into a normalized handoff directory.",
    )

    export_table_crops.add_argument(
        "--mineru-root",
        required=True,
        type=Path,
        help="Existing MinerU output directory.",
    )

    export_table_crops.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Table-crop handoff output directory.",
    )

    adapter_names = tuple(
        spec.name
        for spec in list_table_ocr_adapters()
    )

    reconstruct_tables = subparsers.add_parser(
        "reconstruct-tables",
        help="Reconstruct all canonical table crops through one OCR adapter.",
    )

    reconstruct_input = reconstruct_tables.add_mutually_exclusive_group(
        required=True,
    )

    reconstruct_input.add_argument(
        "--crops",
        type=Path,
        help="Process one canonical table-crop directory.",
    )

    reconstruct_input.add_argument(
        "--crops-folder",
        dest="crops_folder",
        type=Path,
        help=(
            "Process all immediate child directories containing "
            "tables_index.json, sorted by directory name."
        ),
    )

    reconstruct_input.add_argument(
        "--crops-list",
        dest="crops_list",
        type=Path,
        help=(
            "Process canonical table-crop directories listed in a UTF-8 "
            "text file, one path per line. Blank lines and lines beginning "
            "with # are ignored; relative paths are resolved relative to "
            "the list file."
        ),
    )

    reconstruct_tables.add_argument(
        "--adapter",
        choices=adapter_names,
        default="paddleocr-vl",
        help="Table reconstruction adapter.",
    )

    reconstruct_tables.add_argument(
        "--device",
        default="cpu",
        help="Execution device passed to the adapter, for example cpu or gpu:0.",
    )

    reconstruct_tables.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Reconstruction output directory. For one crop root this is the "
            "exact output directory. For multiple crop roots it is treated "
            "as a parent and Tabulus writes to "
            "<out>/<crop-root-name>/<adapter>/. If omitted, each paper uses "
            "<crops>/reconstructions/<adapter>/."
        ),
    )

    evaluate_table_localization_parser = subparsers.add_parser(
        "evaluate-table-localization",
        help="Evaluate Step 1 physical-table localization against gold.",
    )
    evaluate_table_localization_parser.add_argument(
        "--gold", required=True, type=Path,
        help="Step 1 table-localization gold.json.",
    )
    evaluate_table_localization_parser.add_argument(
        "--prediction", required=True, type=Path,
        help="Step 1 production tables_index.json.",
    )
    evaluate_table_localization_parser.add_argument(
        "--out", type=Path, default=None,
        help="Optional evaluation JSON output path.",
    )

    evaluate_reference_table_classification_parser = subparsers.add_parser(
        "evaluate-reference-table-classification",
        help="Evaluate Step 3 reference-table classification against gold.",
    )
    evaluate_reference_table_classification_parser.add_argument(
        "--gold", required=True, type=Path,
        help="Step 3 reference-table-classification gold.json.",
    )
    evaluate_reference_table_classification_parser.add_argument(
        "--prediction", required=True, type=Path,
        help="Step 3 reference_table_classification.json artifact.",
    )
    evaluate_reference_table_classification_parser.add_argument(
        "--out", type=Path, default=None,
        help="Optional evaluation JSON output path.",
    )

    evaluate_reference_matching_parser = subparsers.add_parser(
        "evaluate-reference-matching",
        help="Evaluate Step 5 citation-to-bibliography matching against gold.",
    )
    evaluate_reference_matching_parser.add_argument(
        "--gold", required=True, type=Path,
        help="Step 5 reference-matching gold.json.",
    )
    evaluate_reference_matching_parser.add_argument(
        "--prediction", required=True, type=Path,
        help="Step 5 reference_matches.json artifact.",
    )
    evaluate_reference_matching_parser.add_argument(
        "--out", type=Path, default=None,
        help="Optional evaluation JSON output path.",
    )

    evaluate_reference_resolution_parser = subparsers.add_parser(
        "evaluate-reference-resolution",
        help="Evaluate Step 6 scholarly identity resolution against gold.",
    )
    evaluate_reference_resolution_parser.add_argument(
        "--gold", required=True, type=Path,
        help="Step 6 reference-resolution gold.json.",
    )
    evaluate_reference_resolution_parser.add_argument(
        "--prediction", required=True, type=Path,
        help="Step 6 reference_resolution.json artifact.",
    )
    evaluate_reference_resolution_parser.add_argument(
        "--out", type=Path, default=None,
        help="Optional evaluation JSON output path.",
    )

    evaluate_table_reconstruction_parser = subparsers.add_parser(
        "evaluate-table-reconstruction",
        help=(
            "Evaluate one reconstructed table prediction against a "
            "gold-standard CSV."
        ),
    )

    evaluate_table_reconstruction_parser.add_argument(
        "--gold",
        required=True,
        type=Path,
        help="Gold-standard table CSV.",
    )
    evaluate_table_reconstruction_parser.add_argument(
        "--prediction",
        required=True,
        type=Path,
        help="Reconstructed table prediction CSV.",
    )
    evaluate_table_reconstruction_parser.add_argument(
        "--metric",
        choices=SUPPORTED_TABLE_RECONSTRUCTION_METRICS,
        default="rms",
        help="Table-reconstruction evaluation metric. Default: rms.",
    )
    evaluate_table_reconstruction_parser.add_argument(
        "--text-threshold",
        type=float,
        default=DEFAULT_TEXT_THRESHOLD,
        help="RMS text similarity threshold. Default: 0.5.",
    )
    evaluate_table_reconstruction_parser.add_argument(
        "--number-threshold",
        type=float,
        default=DEFAULT_NUMBER_THRESHOLD,
        help="RMS numeric relative-error threshold. Default: 0.1.",
    )
    evaluate_table_reconstruction_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Optional evaluation JSON output path. If omitted, no "
            "evaluation artifact is written."
        ),
    )

    evaluate_bibliography_parser = subparsers.add_parser(
        "evaluate-bibliography",
        help=(
            "Evaluate one extracted Step 4 bibliography against a "
            "curated gold bibliography."
        ),
    )

    evaluate_bibliography_parser.add_argument(
        "--gold",
        required=True,
        type=Path,
        help="Curated bibliography gold.json.",
    )

    evaluate_bibliography_parser.add_argument(
        "--prediction",
        required=True,
        type=Path,
        help="Step 4 references/bibliography.json artifact.",
    )

    evaluate_bibliography_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Optional pair-level evaluation JSON output path. "
            "If omitted, no evaluation artifact is written."
        ),
    )

    extract_bibliography = subparsers.add_parser(
        "extract-bibliography",
        help="Extract a normalized bibliography from an original PDF using GROBID.",
    )

    extract_bibliography.add_argument(
        "--pdf",
        required=True,
        type=Path,
        help="Original scientific PDF.",
    )

    extract_bibliography.add_argument(
        "--out",
        required=True,
        type=Path,
        help=(
            "Artifact root. Tabulus writes "
            "<out>/references/bibliography.json."
        ),
    )

    extract_bibliography.add_argument(
        "--grobid-url",
        required=True,
        help="GROBID service root, for example http://localhost:8070.",
    )

    extract_bibliography.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_GROBID_TIMEOUT_SECONDS,
        help=(
            "GROBID HTTP timeout in seconds. "
            f"Default: {DEFAULT_GROBID_TIMEOUT_SECONDS}."
        ),
    )

    classify_reference_tables = subparsers.add_parser(
        "classify-reference-tables",
        help="Classify reconstructed tables for reference-like content.",
    )

    classify_input = (
        classify_reference_tables.add_mutually_exclusive_group(
            required=True,
        )
    )

    classify_input.add_argument(
        "--reconstruction",
        type=Path,
        help=(
            "Adapter reconstruction directory containing "
            "batch_summary.json and parsed/."
        ),
    )

    classify_input.add_argument(
        "--crops-folder",
        dest="crops_folder",
        type=Path,
        help=(
            "Process reconstructions for all canonical crop roots directly "
            "inside this folder, using --adapter to select the "
            "reconstruction directory."
        ),
    )

    classify_input.add_argument(
        "--reconstruction-list",
        dest="reconstruction_list",
        type=Path,
        help=(
            "Process reconstruction directories listed in a UTF-8 text "
            "file, one path per line. Blank lines and lines beginning with "
            "# are ignored; relative paths are resolved relative to the "
            "list file."
        ),
    )

    classify_reference_tables.add_argument(
        "--adapter",
        choices=adapter_names,
        default="paddleocr-vl",
        help=(
            "Reconstruction adapter to select when --crops-folder is used."
        ),
    )

    classify_reference_tables.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Classification manifest path. If omitted, TabulusBench "
            "reconstruction paths are mapped to the canonical "
            "tabulus_runs/step3/{controlled|production}/... location. "
            "Other layouts retain the reconstruction-directory default."
        ),
    )

    match_references = subparsers.add_parser(
        "match-references",
        help="Match selected reference tables to bibliography entries.",
    )

    match_references.add_argument(
        "--selected",
        required=True,
        type=Path,
        help="Stage 3 selected_reference_tables.json manifest.",
    )

    match_references.add_argument(
        "--bibliography",
        required=True,
        type=Path,
        help="Stage 4 references/bibliography.json artifact.",
    )

    match_references.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Optional reference_matches.json output path. If omitted, "
            "Tabulus writes references/reference_matches.json inside the "
            "reconstruction directory."
        ),
    )

    resolve_references = subparsers.add_parser(
        "resolve-references",
        help=(
            "Validate and resolve Stage 5-linked bibliography "
            "references using Crossref, CORE, and bounded LLM adjudication."
        ),
    )

    resolve_references.add_argument(
        "--bibliography",
        required=True,
        type=Path,
        help="Stage 4 references/bibliography.json artifact.",
    )

    resolve_references.add_argument(
        "--reference-matches",
        required=False,
        action="append",
        type=Path,
        help=(
            "Stage 5 reference_matches.json artifact. "
            "Repeat this option for multiple reconstruction adapters. "
            "Do not combine with --reference-matches-root/--paper."
        ),
    )

    resolve_references.add_argument(
        "--reference-matches-root",
        default=None,
        type=Path,
        help=(
            "Experiment root under which Tabulus discovers one "
            "Stage 5 reference_matches.json artifact per reconstruction "
            "adapter for the paper named by --paper. "
            "Do not combine with explicit --reference-matches."
        ),
    )

    resolve_references.add_argument(
        "--paper",
        default=None,
        help=(
            "Exact paper directory/name used for paper-level Stage 5 "
            "artifact discovery. Requires --reference-matches-root."
        ),
    )

    resolve_references.add_argument(
        "--reference-context",
        default=None,
        type=Path,
        help=(
            "Optional reference_context.json artifact containing "
            "body-text citation contexts extracted from MinerU. "
            "When omitted, document context is disabled."
        ),
    )

    resolve_references.add_argument(
        "--out",
        required=True,
        type=Path,
        help=(
            "Artifact root. Tabulus writes "
            "<out>/references/reference_resolution.json."
        ),
    )

    resolve_references.add_argument(
        "--crossref-mailto",
        default=None,
        help=(
            "Contact email sent to Crossref. If omitted, "
            "TABULUS_CROSSREF_MAILTO is used."
        ),
    )

    resolve_references.add_argument(
        "--llm-base-url",
        default=None,
        help=(
            "OpenAI-compatible LLM base URL. If omitted, "
            "TABULUS_LLM_BASE_URL is used."
        ),
    )

    resolve_references.add_argument(
        "--llm-model",
        default=None,
        help=(
            "LLM model identifier. If omitted, "
            "TABULUS_LLM_MODEL is used."
        ),
    )

    resolve_references.add_argument(
        "--llm-provider",
        default=None,
        help=(
            "Provider label recorded for the primary "
            "OpenAI-compatible LLM. If omitted, "
            "TABULUS_LLM_PROVIDER is used; if unset, "
            "'openai-compatible' is recorded."
        ),
    )

    resolve_references.add_argument(
        "--core-api-key-env",
        default="CORE_API_KEY",
        help=(
            "Environment variable containing the CORE API key. "
            "Default: CORE_API_KEY."
        ),
    )

    resolve_references.add_argument(
        "--llm-api-key-env",
        default="TABULUS_LLM_API_KEY",
        help=(
            "Environment variable containing the primary LLM API key. "
            "Default: TABULUS_LLM_API_KEY."
        ),
    )

    resolve_references.add_argument(
        "--fallback-llm-base-url",
        default=None,
        help=(
            "Optional fallback OpenAI-compatible LLM base URL. "
            "If omitted, TABULUS_FALLBACK_LLM_BASE_URL is used "
            "when configured."
        ),
    )

    resolve_references.add_argument(
        "--fallback-llm-model",
        default=None,
        help=(
            "Optional fallback LLM model identifier. "
            "If omitted, TABULUS_FALLBACK_LLM_MODEL is used "
            "when configured."
        ),
    )

    resolve_references.add_argument(
        "--fallback-llm-api-key-env",
        default="TABULUS_FALLBACK_LLM_API_KEY",
        help=(
            "Environment variable containing the fallback LLM API key. "
            "Default: TABULUS_FALLBACK_LLM_API_KEY."
        ),
    )

    export_resolved_csv = subparsers.add_parser(
        "export-resolved-csv",
        help=(
            "Export Step 7 bibliography-resolved CSVs from "
            "Step 5 matches and the Step 6 resolution registry."
        ),
    )

    export_resolved_csv.add_argument(
        "--reference-matches",
        required=True,
        type=Path,
        help="Step 5 references/reference_matches.json artifact.",
    )

    export_resolved_csv.add_argument(
        "--reference-resolution",
        required=True,
        type=Path,
        help="Step 6 references/reference_resolution.json artifact.",
    )

    export_resolved_csv.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Resolved CSV output directory. If omitted, Tabulus writes "
            "resolved_reference_tables/ inside the reconstruction directory."
        ),
    )

    export_resolved_csv.add_argument(
        "--merge-continuations",
        action="store_true",
        help=(
            "Also create logical merged CSVs for explicit Step 1 "
            "continuation groups when deterministic column compatibility "
            "checks succeed. Physical resolved CSVs are always retained."
        ),
    )

    export_resolved_csv.add_argument(
        "--tables-index",
        type=Path,
        default=None,
        help=(
            "Optional Step 1 tables_index.json for merging or ORKG structure evidence. "
            "Normally inferred from the canonical crop root."
        ),
    )
    export_resolved_csv.add_argument(
        "--reconstruction-root", type=Path,
        help="Local Step 2 reconstruction directory for relocated artifacts.",
    )
    export_resolved_csv.add_argument(
        "--orkg", action="store_true",
        help="Also produce an ORKG-compatible projection with a structural audit manifest.",
    )
    export_resolved_csv.add_argument("--step7-llm-base-url", help="Override the shared LLM base URL.")
    export_resolved_csv.add_argument("--step7-llm-model", help="Override the shared LLM model.")
    export_resolved_csv.add_argument("--step7-llm-provider", help="Override the shared provider label.")
    export_resolved_csv.add_argument("--step7-llm-api-key-env", help="Read the Step 7 key from this variable.")
    export_resolved_csv.add_argument(
        "--allow-uncovered-identities", action="store_true",
        help="Retain links without independent identities in controlled gold_index inputs.",
    )

    physical = subparsers.add_parser(
        "evaluate-step7-physical",
        help="Score original physical Step 7 table grids with exact match, RMS, or GriTS-Con.",
    )
    physical.add_argument("--prediction", required=True, type=Path, help="Physical resolved_tables.json manifest.")
    physical_gold = physical.add_mutually_exclusive_group(required=True)
    physical_gold.add_argument("--gold", type=Path, help="Physical Step 7 gold manifest.")
    physical_gold.add_argument("--benchmark-paper", type=Path, help="Paper root containing step7_resolved_tables/gold.json.")
    physical_gold.add_argument("--step2-gold", type=Path, help="Canonical Step 2 directory with tables_index.json and tables/.")
    physical.add_argument("--alignment", type=Path, help="JSON mapping prediction table IDs to gold fragment keys.")
    selection = physical.add_mutually_exclusive_group()
    selection.add_argument("--metric", choices=("exact", "rms", "exact-mapping", "grits-con", "both"), default="both")
    selection.add_argument("--metrics", nargs="+", choices=SUPPORTED_TABLE_RECONSTRUCTION_METRICS)
    physical.add_argument("--fragment-keys", nargs="+", help="Explicit gold fragment subset.")
    physical.add_argument("--workers", type=int, default=1)
    physical.add_argument("--checkpoint-dir", type=Path)
    physical.add_argument("--resume", action="store_true")
    physical.add_argument("--text-threshold", type=float, default=DEFAULT_TEXT_THRESHOLD)
    physical.add_argument("--number-threshold", type=float, default=DEFAULT_NUMBER_THRESHOLD)
    physical.add_argument("--out", type=Path, help="Write the complete per-fragment JSON report.")

    batch = subparsers.add_parser("evaluate-table-batch", help="Resume and parallelize explicit physical-grid comparisons.")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--metrics", nargs="+", choices=SUPPORTED_TABLE_RECONSTRUCTION_METRICS,
                       default=["rms", "exact-mapping", "exact"])
    batch.add_argument("--workers", type=int, default=1)
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--text-threshold", type=float, default=DEFAULT_TEXT_THRESHOLD)
    batch.add_argument("--number-threshold", type=float, default=DEFAULT_NUMBER_THRESHOLD)
    aggregate = subparsers.add_parser("aggregate-table-evaluations", help="Pool completed independent batch runs.")
    aggregate.add_argument("--runs", nargs="+", type=Path, required=True)
    aggregate.add_argument("--out", type=Path, required=True)

    evaluate_step7 = subparsers.add_parser(
        "evaluate-step7", help="Evaluate structural plans, citations and identities separately.",
    )
    evaluate_step7.add_argument("--prediction", required=True, type=Path, help="Step 7 ORKG manifest.")
    gold_source = evaluate_step7.add_mutually_exclusive_group(required=True)
    gold_source.add_argument("--gold", type=Path, help="Independently annotated Step 7 evaluation JSON.")
    gold_source.add_argument("--benchmark-paper", type=Path, help="TabulusBench paper root for development checks.")
    evaluate_step7.add_argument("--alignment", type=Path, help="Optional evaluation-only coordinate and index crosswalk.")
    evaluate_step7.add_argument("--out", type=Path, help="Write the metrics as JSON.")

    return parser


def _profile_one_pdf(
    args: argparse.Namespace,
    *,
    pdf_path: Path,
    backend: str,
    batch_size: int,
) -> None:
    output_root = (
        args.out
        if args.out is not None
        else default_profile_output_root(
            pdf_path,
            profiler=args.profiler,
            backend=backend,
        )
    )

    if args.table_crops_out is None:
        table_crops_output = default_table_crops_output_root(pdf_path)
    elif batch_size == 1:
        table_crops_output = args.table_crops_out
    else:
        table_crops_output = (
            Path(args.table_crops_out) / pdf_path.stem
        )

    print()
    print("PDF profiling configuration:")
    print(f"  PDF: {pdf_path}")
    print(f"  Profiler: {args.profiler}")
    print(f"  Backend: {backend}")
    print(f"  Method: {args.method}")
    print(f"  Output root: {output_root}")
    print(
        "  Export table crops: "
        f"{'yes' if args.export_table_crops else 'no'}"
    )
    if args.export_table_crops:
        print(f"  Table-crops output: {table_crops_output}")

    if args.profiler == "mineru":
        run_dir = run_mineru(
            pdf_path=pdf_path,
            output_dir=output_root,
            requested_backend=backend,
            effort=args.effort,
            method=args.method,
        )
    else:
        raise ValueError(
            f"Unsupported profiler: {args.profiler}"
        )

    print()
    print(f"PDF profiling completed: {run_dir}")

    if args.export_table_crops:
        crop_result = export_mineru_table_crops(
            mineru_output_dir=run_dir,
            output_dir=table_crops_output,
        )

        print()
        print("Canonical table-crop export completed:")
        print(f"  Tables found: {crop_result.tables_found}")
        print(f"  Crops saved: {crop_result.crops_saved}")
        print(f"  Index: {crop_result.index_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "profile":
        backend = select_backend(args.backend)
        pdf_paths = resolve_pdf_inputs(
            pdf=args.pdf,
            folder=args.folder,
            pdf_list=args.pdf_list,
        )

        print()
        print("PDF input selection:")
        print(f"  PDFs detected: {len(pdf_paths)}")
        for index, pdf_path in enumerate(pdf_paths, start=1):
            print(f"  {index}. {pdf_path}")

        for index, pdf_path in enumerate(pdf_paths, start=1):
            print()
            print(
                "============================================================"
            )
            print(
                f"Processing PDF {index}/{len(pdf_paths)}: "
                f"{pdf_path.name}"
            )
            print(
                "============================================================"
            )
            _profile_one_pdf(
                args,
                pdf_path=pdf_path,
                backend=backend,
                batch_size=len(pdf_paths),
            )

        print()
        print("PDF profiling batch completed:")
        print(f"  Papers processed: {len(pdf_paths)}")

        return

    if args.command == "export-table-crops":
        result = export_mineru_table_crops(
            mineru_output_dir=args.mineru_root,
            output_dir=args.out,
        )

        print()
        print("Table-crop export completed:")
        print(f"  Tables found: {result.tables_found}")
        print(f"  Crops saved: {result.crops_saved}")
        print(f"  Index: {result.index_path}")
        return

    if args.command == "reconstruct-tables":
        crop_roots = resolve_crop_inputs(
            crops=args.crops,
            crops_folder=args.crops_folder,
            crops_list=args.crops_list,
        )

        adapter = create_table_ocr_adapter(
            args.adapter,
            device=args.device,
        )

        if not adapter.capabilities.supports_device(args.device):
            raise ValueError(
                f"Adapter {args.adapter!r} does not support device "
                f"{args.device!r}."
            )

        print()
        print("Table reconstruction input selection:")
        print(f"  Papers detected: {len(crop_roots)}")
        for index, crop_root in enumerate(crop_roots, start=1):
            print(f"  {index}. {crop_root}")

        totals = {
            "tables_requested": 0,
            "tables_ok": 0,
            "tables_empty": 0,
            "tables_error": 0,
            "prediction_csvs": 0,
        }

        for index, crop_root in enumerate(crop_roots, start=1):
            if args.out is None:
                output_dir = default_table_reconstruction_output_root(
                    crop_root,
                    adapter_name=args.adapter,
                )
            elif len(crop_roots) == 1:
                output_dir = args.out
            else:
                output_dir = (
                    Path(args.out)
                    / crop_root.name
                    / args.adapter
                )

            print()
            print(
                "============================================================"
            )
            print(
                f"Reconstructing paper {index}/{len(crop_roots)}: "
                f"{crop_root.name}"
            )
            print(
                "============================================================"
            )
            print()
            print("Table reconstruction configuration:")
            print(f"  Crops: {crop_root}")
            print(f"  Adapter: {args.adapter}")
            print(f"  Device: {args.device}")
            print(f"  Output: {output_dir}")

            result = run_table_ocr_batch(
                crop_root=crop_root,
                output_dir=output_dir,
                adapter=adapter,
            )

            print()
            print("Table reconstruction completed:")
            print(f"  Tables requested: {result.tables_requested}")
            print(f"  Tables ok: {result.tables_ok}")
            print(f"  Tables empty: {result.tables_empty}")
            print(f"  Tables error: {result.tables_error}")
            print(f"  Prediction CSVs: {result.prediction_csvs}")
            print(f"  Summary: {result.summary_path}")

            for key in totals:
                totals[key] += getattr(result, key)

        print()
        print("Table reconstruction batch completed:")
        print(f"  Papers processed: {len(crop_roots)}")
        print(f"  Adapter: {args.adapter}")
        print(f"  Device: {args.device}")
        print(f"  Tables requested: {totals['tables_requested']}")
        print(f"  Tables ok: {totals['tables_ok']}")
        print(f"  Tables empty: {totals['tables_empty']}")
        print(f"  Tables error: {totals['tables_error']}")
        print(f"  Prediction CSVs: {totals['prediction_csvs']}")
        return

    if args.command == "evaluate-table-localization":
        result = evaluate_table_localization(args.gold, args.prediction)
        output_path = result.write_json(args.out) if args.out is not None else None

        print()
        print("Table localization evaluation completed:")
        print(f"  Gold fragments: {result.gold_fragments}")
        print(f"  Predicted fragments: {result.predicted_fragments}")
        print(f"  Matched fragments: {result.matched_fragments}")
        print(f"  False positives: {result.false_positives}")
        print(f"  False negatives: {result.false_negatives}")
        print(f"  Precision: {100.0 * result.precision:.4f}%")
        print(f"  Recall: {100.0 * result.recall:.4f}%")
        print(f"  F1: {100.0 * result.f1:.4f}%")
        if output_path is not None:
            print(f"  Evaluation JSON: {output_path}")
        return

    if args.command == "evaluate-reference-table-classification":
        result = evaluate_reference_table_classification(
            args.gold,
            args.prediction,
        )
        output_path = result.write_json(args.out) if args.out is not None else None

        print()
        print("Reference-table classification evaluation completed:")
        print(
            "  Confusion matrix: "
            f"TP={result.true_positives} "
            f"FP={result.false_positives} "
            f"TN={result.true_negatives} "
            f"FN={result.false_negatives}"
        )
        print(f"  Precision: {100.0 * result.precision:.4f}%")
        print(f"  Recall: {100.0 * result.recall:.4f}%")
        print(f"  F1: {100.0 * result.f1:.4f}%")
        if result.specificity is None:
            print("  Specificity: undefined (no negative gold examples)")
        else:
            print(f"  Specificity: {100.0 * result.specificity:.4f}%")
        print(f"  Accuracy: {100.0 * result.accuracy:.4f}%")
        if result.balanced_accuracy is None:
            print("  Balanced accuracy: undefined (single-class gold)")
        else:
            print(
                "  Balanced accuracy: "
                f"{100.0 * result.balanced_accuracy:.4f}%"
            )
        if output_path is not None:
            print(f"  Evaluation JSON: {output_path}")
        return

    if args.command == "evaluate-reference-matching":
        result = evaluate_reference_matching(args.gold, args.prediction)
        output_path = result.write_json(args.out) if args.out is not None else None

        print()
        print("Reference matching evaluation completed:")
        print(
            f"  Tables aligned: "
            f"{result.aligned_tables}/{result.gold_tables}"
        )
        print(
            f"  Reference-column accuracy: "
            f"{100.0 * result.reference_column_accuracy:.4f}%"
        )
        print(
            f"  Exact citation-cell accuracy: "
            f"{100.0 * result.exact_cell_accuracy:.4f}%"
        )
        print(f"  Link TP: {result.link_true_positives}")
        print(f"  Link FP: {result.link_false_positives}")
        print(f"  Link FN: {result.link_false_negatives}")
        print(f"  Link precision: {100.0 * result.link_precision:.4f}%")
        print(f"  Link recall: {100.0 * result.link_recall:.4f}%")
        print(f"  Link F1: {100.0 * result.link_f1:.4f}%")
        if output_path is not None:
            print(f"  Evaluation JSON: {output_path}")
        return

    if args.command == "evaluate-reference-resolution":
        result = evaluate_reference_resolution(args.gold, args.prediction)
        output_path = result.write_json(args.out) if args.out is not None else None

        print()
        print("Reference resolution evaluation completed:")
        print(f"  Gold targets: {result.gold_targets}")
        print(f"  Matched predictions: {result.matched_predictions}")
        print(f"  Resolved targets: {result.resolved_targets}")
        print(f"  Rejected targets: {result.rejected_targets}")
        print(f"  Resolution yield: {100.0 * result.resolution_yield:.4f}%")
        print(
            "  DOI P/R/F1: "
            f"{100.0 * result.doi_precision:.4f}% / "
            f"{100.0 * result.doi_recall:.4f}% / "
            f"{100.0 * result.doi_f1:.4f}%"
        )
        print(f"  Title accuracy: {100.0 * result.title_accuracy:.4f}%")
        print(f"  Authors accuracy: {100.0 * result.authors_accuracy:.4f}%")
        print(f"  Year accuracy: {100.0 * result.year_accuracy:.4f}%")
        print(f"  Venue accuracy: {100.0 * result.venue_accuracy:.4f}%")
        if output_path is not None:
            print(f"  Evaluation JSON: {output_path}")
        return

    if args.command == "evaluate-table-reconstruction":
        result = evaluate_table_reconstruction(
            args.gold,
            args.prediction,
            metric=args.metric,
            text_threshold=args.text_threshold,
            number_threshold=args.number_threshold,
        )

        output_path = None
        if args.out is not None:
            output_path = result.write_json(args.out)

        print()
        print("Table reconstruction evaluation completed:")
        print(f"  Gold: {result.gold_csv}")
        print(f"  Prediction: {result.prediction_csv}")
        print(
            "  Metric: "
            f"{result.metric_name} ({result.metric_short_name})"
        )
        print(f"  Score scale: {result.score_scale}")
        print(f"  {result.metric_short_name} precision: {result.precision:.6f}")
        print(f"  {result.metric_short_name} recall: {result.recall:.6f}")
        print(f"  {result.metric_short_name} F1: {result.f1:.6f}")
        if args.metric == "exact":
            counts = result.exact_cells
            assert counts is not None
            print(f"  Exact grid match: {counts.exact_grid}")
        if output_path is not None:
            print(f"  Evaluation JSON: {output_path}")

        return

    if args.command == "evaluate-bibliography":
        result = evaluate_bibliography(
            args.gold,
            args.prediction,
        )

        output_path = None

        if args.out is not None:
            output_path = result.write_json(
                args.out
            )

        print()
        print("Bibliography evaluation completed:")
        print(f"  Gold: {result.gold_path}")
        print(
            f"  Prediction: "
            f"{result.prediction_path}"
        )
        print(
            f"  Gold entries: "
            f"{result.gold_entries}"
        )
        print(
            f"  Predicted entries: "
            f"{result.predicted_entries}"
        )
        print(
            f"  Content precision: "
            f"{100.0 * result.content_precision:.4f}%"
        )
        print(
            f"  Content recall: "
            f"{100.0 * result.content_recall:.4f}%"
        )
        print(
            f"  Content F1: "
            f"{100.0 * result.content_f1:.4f}%"
        )
        print(
            f"  Strict entry TP: "
            f"{result.strict_entry_true_positives}"
        )
        print(
            f"  Strict entry FP: "
            f"{result.strict_entry_false_positives}"
        )
        print(
            f"  Strict entry FN: "
            f"{result.strict_entry_false_negatives}"
        )
        print(
            f"  Strict entry precision: "
            f"{100.0 * result.strict_entry_precision:.4f}%"
        )
        print(
            f"  Strict entry recall: "
            f"{100.0 * result.strict_entry_recall:.4f}%"
        )
        print(
            f"  Strict entry F1: "
            f"{100.0 * result.strict_entry_f1:.4f}%"
        )
        print(
            f"  One-to-one: "
            f"{result.one_to_one_gold}"
        )
        print(
            f"  Split groups: "
            f"{result.split_gold_groups}"
        )
        print(
            f"  Merge groups: "
            f"{result.merge_groups}"
        )
        print(
            f"  Unmatched gold: "
            f"{result.unmatched_gold}"
        )
        print(
            f"  Unmatched predictions: "
            f"{result.unmatched_pred}"
        )

        if output_path is not None:
            print(
                f"  Evaluation JSON: "
                f"{output_path}"
            )

        return

    if args.command == "extract-bibliography":
        print()
        print("Bibliography extraction configuration:")
        print(f"  PDF: {args.pdf}")
        print(f"  Artifact root: {args.out}")
        print(f"  GROBID URL: {args.grobid_url}")
        print(f"  Timeout seconds: {args.timeout_seconds}")

        output_path = extract_bibliography_artifact(
            args.pdf,
            args.out,
            grobid_url=args.grobid_url,
            timeout_seconds=args.timeout_seconds,
        )

        print()
        print("Bibliography extraction completed:")
        print(f"  Output: {output_path}")
        return

    if args.command == "classify-reference-tables":
        reconstruction_dirs = resolve_reconstruction_inputs(
            reconstruction=args.reconstruction,
            crops_folder=args.crops_folder,
            reconstruction_list=args.reconstruction_list,
            adapter_name=args.adapter,
        )

        if args.out is not None and len(reconstruction_dirs) != 1:
            raise ValueError(
                "--out can only be used when exactly one reconstruction "
                "directory is selected. Multi-paper classification uses "
                "the canonical Step 3 output path for each reconstruction."
            )

        print()
        print("Reference-table classification input selection:")
        print(f"  Reconstructions detected: {len(reconstruction_dirs)}")
        for index, reconstruction_dir in enumerate(
            reconstruction_dirs,
            start=1,
        ):
            print(f"  {index}. {reconstruction_dir}")

        total_tables = 0
        total_reference_tables = 0

        for index, reconstruction_dir in enumerate(
            reconstruction_dirs,
            start=1,
        ):
            output_path = (
                args.out
                if args.out is not None
                else default_reference_table_classification_output(
                    reconstruction_dir
                )
            )

            print()
            print("============================================================")
            print(
                "Classifying reconstruction "
                f"{index}/{len(reconstruction_dirs)}: "
                f"{reconstruction_dir}"
            )
            print("============================================================")
            print()
            print("Reference-table classification configuration:")
            print(f"  Reconstruction: {reconstruction_dir}")
            print(f"  Output: {output_path}")

            result = classify_reconstruction_tables(
                reconstruction_dir,
                output_path=output_path,
            )

            print()
            print("Reference-table classification completed:")
            print(f"  Tables considered: {result.tables_considered}")
            print(
                "  Reference tables found: "
                f"{result.reference_tables_found}"
            )
            print(f"  Manifest: {result.output_path}")

            total_tables += result.tables_considered
            total_reference_tables += result.reference_tables_found

        print()
        print("Reference-table classification batch completed:")
        print(
            f"  Reconstructions processed: {len(reconstruction_dirs)}"
        )
        print(f"  Tables considered: {total_tables}")
        print(f"  Reference tables found: {total_reference_tables}")
        print(
            "  Non-reference tables: "
            f"{total_tables - total_reference_tables}"
        )
        return

    if args.command == "match-references":
        print()
        print("Reference matching configuration:")
        print(f"  Selected tables: {args.selected}")
        print(f"  Bibliography: {args.bibliography}")
        if args.out is not None:
            print(f"  Output: {args.out}")

        result = match_selected_reference_tables(
            args.selected,
            args.bibliography,
            output_path=args.out,
        )

        print()
        print("Reference matching completed:")
        print(
            "  Reference tables selected: "
            f"{result.reference_tables_selected}"
        )
        print(
            "  Reference tables checked: "
            f"{result.reference_tables_checked}"
        )
        print(
            "  Reference tables skipped: "
            f"{result.reference_tables_skipped}"
        )
        print(f"  Output: {result.output_path}")
        return

    if args.command == "resolve-references":
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
        )

        reference_match_paths = (
            _resolve_reference_match_paths(
                explicit_paths=args.reference_matches,
                search_root=args.reference_matches_root,
                paper_name=args.paper,
            )
        )

        crossref_mailto = (
            args.crossref_mailto.strip()
            if args.crossref_mailto is not None
            else _required_environment_value(
                "TABULUS_CROSSREF_MAILTO"
            )
        )

        llm_base_url = (
            args.llm_base_url.strip()
            if args.llm_base_url is not None
            else _required_environment_value(
                "TABULUS_LLM_BASE_URL"
            )
        )

        llm_model = (
            args.llm_model.strip()
            if args.llm_model is not None
            else _required_environment_value(
                "TABULUS_LLM_MODEL"
            )
        )

        llm_provider = (
            args.llm_provider.strip()
            if args.llm_provider is not None
            else os.environ.get(
                "TABULUS_LLM_PROVIDER",
                "",
            ).strip()
        )

        if not llm_provider:
            llm_provider = "openai-compatible"

        core_api_key = _required_environment_value(
            args.core_api_key_env
        )

        llm_api_key = _required_environment_value(
            args.llm_api_key_env
        )

        fallback_llm_base_url = (
            args.fallback_llm_base_url.strip()
            if args.fallback_llm_base_url is not None
            else os.environ.get(
                "TABULUS_FALLBACK_LLM_BASE_URL",
                "",
            ).strip()
        )

        fallback_llm_model = (
            args.fallback_llm_model.strip()
            if args.fallback_llm_model is not None
            else os.environ.get(
                "TABULUS_FALLBACK_LLM_MODEL",
                "",
            ).strip()
        )

        fallback_llm_api_key = os.environ.get(
            args.fallback_llm_api_key_env,
            "",
        ).strip()

        fallback_values = (
            fallback_llm_base_url,
            fallback_llm_model,
            fallback_llm_api_key,
        )

        fallback_requested = any(
            fallback_values
        )

        if (
            fallback_requested
            and not all(fallback_values)
        ):
            raise ValueError(
                "Fallback LLM configuration is incomplete. "
                "Set fallback base URL, model, and API key together."
            )

        print()
        print("Reference resolution configuration:")
        print(f"  Bibliography: {args.bibliography}")
        print(
            "  Reference match artifacts: "
            f"{len(reference_match_paths)}"
        )

        if args.reference_matches_root is not None:
            print(
                "  Reference match discovery root: "
                f"{args.reference_matches_root}"
            )
            print(
                "  Paper: "
                f"{args.paper}"
            )

        for path in reference_match_paths:
            print(f"    - {path}")

        if args.reference_context is None:
            print("  Document context: disabled")
        else:
            print(
                f"  Document context: {args.reference_context}"
            )

        print(f"  Artifact root: {args.out}")
        print("  Crossref mailto configured: yes")
        print(f"  CORE API key env: {args.core_api_key_env}")
        print(f"  Primary LLM provider: {llm_provider}")
        print(f"  Primary LLM base URL: {llm_base_url}")
        print(f"  Primary LLM model: {llm_model}")
        print(f"  Primary LLM API key env: {args.llm_api_key_env}")
        print("  LLM processing: enabled")

        if fallback_requested:
            print("  Fallback LLM: enabled")
            print(
                "  Fallback LLM base URL: "
                f"{fallback_llm_base_url}"
            )
            print(
                "  Fallback LLM model: "
                f"{fallback_llm_model}"
            )
            print(
                "  Fallback LLM API key env: "
                f"{args.fallback_llm_api_key_env}"
            )
            print(
                "  LLM failover policy: "
                "primary first on every adjudication"
            )
        else:
            print("  Fallback LLM: disabled")

        print("  Maximum scholarly-search retries: 1")

        resolve_kwargs = {
            "crossref_mailto": crossref_mailto,
            "core_api_key": core_api_key,
            "llm_base_url": llm_base_url,
            "llm_api_key": llm_api_key,
            "llm_model": llm_model,
            "llm_provider": llm_provider,
        }

        if fallback_requested:
            resolve_kwargs.update(
                {
                    "fallback_llm_base_url": (
                        fallback_llm_base_url
                    ),
                    "fallback_llm_api_key": (
                        fallback_llm_api_key
                    ),
                    "fallback_llm_model": (
                        fallback_llm_model
                    ),
                }
            )

        if args.reference_context is not None:
            resolve_kwargs[
                "reference_context_path"
            ] = args.reference_context

        result = resolve_reference_artifact(
            args.bibliography,
            reference_match_paths,
            args.out,
            **resolve_kwargs,
        )

        print()
        print("Reference resolution completed:")
        print(
            f"  Unique bibliography entries: "
            f"{result.target_count}"
        )
        print(
            "  Validated with DOI: "
            f"{result.validated_with_doi}"
        )
        print(
            "  Validated without DOI: "
            f"{result.validated_without_doi}"
        )
        print(f"  Rejected: {result.rejected}")
        print(
            "  LLM-adjudicated entries: "
            f"{result.llm_adjudicated_count}"
        )
        print(
            f"  Retry searches used: "
            f"{result.retry_count}"
        )
        print(f"  Output: {result.output_path}")
        return

    if args.command == "evaluate-step7-physical":
        import json

        gold_path = args.gold
        if args.benchmark_paper is not None:
            gold_path = args.benchmark_paper / "step7_resolved_tables" / "gold.json"
        gold_directory = args.step2_gold or gold_path.resolve().parent
        if args.checkpoint_dir is not None and args.checkpoint_dir.resolve().is_relative_to(gold_directory.resolve()):
            raise ValueError("The checkpoint directory must be outside the gold directory.")
        if args.out is not None:
            output = args.out.resolve()
            if output.is_relative_to(gold_directory.resolve()):
                raise ValueError("The evaluation output must be outside the Step 7 gold directory.")
        result = evaluate_step7_physical(
            args.prediction, gold_path, alignment_path=args.alignment, metric=args.metric,
            metrics=args.metrics, canonical_gold_root=args.step2_gold, fragment_keys=args.fragment_keys,
            workers=args.workers, checkpoint_dir=args.checkpoint_dir, resume=args.resume,
            text_threshold=args.text_threshold, number_threshold=args.number_threshold,
        )
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(payload, end="")
        else:
            if args.out.resolve() in {Path(item["path"]) for item in result["inputs"]}:
                raise ValueError("The evaluation output aliases an input artifact.")
            from tabulus.evaluation.batch import atomic_text
            args.out.parent.mkdir(parents=True, exist_ok=True)
            atomic_text(args.out, payload)
            print(json.dumps({"coverage": result["coverage"], "macro": result["macro"]}, indent=2))
            print(f"Evaluation JSON: {args.out}")
        return

    if args.command in {"evaluate-table-batch", "aggregate-table-evaluations"}:
        import json
        from tabulus.evaluation.batch import aggregate_evaluation_runs, evaluate_pairs
        from tabulus.evaluation.grid_inputs import load_fragment_manifest
        if args.command == "evaluate-table-batch":
            result = evaluate_pairs(
                load_fragment_manifest(args.manifest), metrics=args.metrics, workers=args.workers,
                output_dir=args.out, resume=args.resume,
                text_threshold=args.text_threshold, number_threshold=args.number_threshold,
            )
        else:
            result = aggregate_evaluation_runs(args.runs, args.out)
        print(json.dumps(result["groups"], indent=2))
        return

    if args.command == "evaluate-step7":
        import json

        from tabulus.evaluation.step7 import evaluate_step7

        if args.out is not None:
            output = args.out.resolve()
            sources = {p.resolve() for p in (args.gold, args.prediction, args.alignment) if p is not None}
            if output in sources or (
                args.benchmark_paper is not None
                and any(
                    output.is_relative_to(directory.resolve())
                    for directory in args.benchmark_paper.glob("step[1-7]_*")
                )
            ):
                raise ValueError("The Step 7 evaluation output must be separate from its inputs.")
        result = evaluate_step7(
            args.prediction, gold_path=args.gold, benchmark_paper=args.benchmark_paper,
            alignment_path=args.alignment,
        )
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
        return

    if args.command == "export-resolved-csv":
        if (
            args.tables_index is not None
            and not (args.merge_continuations or args.orkg)
        ):
            raise ValueError(
                "--tables-index requires --merge-continuations or --orkg."
            )

        print()
        print("Resolved CSV export configuration:")
        print(
            f"  Reference matches: {args.reference_matches}"
        )
        print(
            "  Reference resolution: "
            f"{args.reference_resolution}"
        )
        print(
            "  Merge continuations: "
            f"{'yes' if args.merge_continuations else 'no'}"
        )

        if args.tables_index is not None:
            print(
                f"  Tables index: {args.tables_index}"
            )

        if args.out is not None:
            print(f"  Output directory: {args.out}")

        result = export_resolved_csvs(
            args.reference_matches,
            args.reference_resolution,
            output_dir=args.out,
            merge_continuations=args.merge_continuations,
            tables_index_path=args.tables_index,
            reconstruction_root=args.reconstruction_root,
            orkg=args.orkg,
            allow_uncovered_identities=args.allow_uncovered_identities,
            structure_planner=(
                OpenAICompatibleStructurePlanner(
                    base_url=args.step7_llm_base_url, model=args.step7_llm_model,
                    provider=args.step7_llm_provider, api_key_env=args.step7_llm_api_key_env,
                )
                if args.orkg else None
            ),
        )

        print()
        print("Resolved CSV export completed:")
        print(
            "  Physical tables exported: "
            f"{result.tables_exported}"
        )
        print(f"  Output directory: {result.output_dir}")
        print(f"  Manifest: {result.manifest_path}")
        if result.orkg_manifest_path is not None:
            print(f"  ORKG manifest: {result.orkg_manifest_path}")

        if result.merge_continuations:
            merged = sum(
                1
                for group in result.continuation_groups
                if group.get("merge_status") == "merged"
            )
            partial = sum(
                1
                for group in result.continuation_groups
                if group.get("merge_status") == "partial"
            )
            incompatible = sum(
                1
                for group in result.continuation_groups
                if group.get("merge_status") == "incompatible"
            )
            incomplete = sum(
                1
                for group in result.continuation_groups
                if group.get("merge_status") == "incomplete"
            )

            print(
                "  Continuation groups considered: "
                f"{len(result.continuation_groups)}"
            )
            print(f"  Continuation groups merged: {merged}")
            print(
                "  Continuation groups partially merged: "
                f"{partial}"
            )
            print(
                "  Continuation groups incompatible: "
                f"{incompatible}"
            )
            print(
                "  Continuation groups incomplete: "
                f"{incomplete}"
            )

        return

    parser.print_help()


if __name__ == "__main__":
    main()
