"""Evaluate native MinerU and PDF text/spatial baselines on the 65 JVSTA fragments.

Uses archived original MinerU output (no new inference) and exactly the images
provided to the controlled Step 2 experiment. Data folders are read-only apart
from evaluation output in tabulus-runs/evaluation/jvsta/step2-metrics/baselines.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path

import pymupdf
from tabulus.evaluation import FragmentPair, GridInput, aggregate_grid_results, evaluate_pairs
from tabulus.evaluation.batch import atomic_json, atomic_text, content_hash
from tabulus.evaluation.table_baselines import locate_crop, extract_pdf_grid, mineru_bbox, match_regions
from tabulus.resolved_export.csv_io import read_csv
from tabulus.table_ocr.parsing import parse_native_markdown

PAPERS = {"P251": ("Miikkulainen_2013", 44), "P252": ("Puurunen_2005", 21)}
METRICS = ("rms", "exact-mapping", "exact", "grits-con")
ADAPTERS = ("mineru-native", "pdf-text-layer")
IOU_THRESHOLD = .50


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def existing(paths):
    for path in paths:
        if path.is_file() and path.stat().st_size:
            return path
    return None


def csv_string(rows):
    handle=io.StringIO(newline="")
    csv.writer(handle).writerows(rows)
    return handle.getvalue()


def source_candidates(roots):
    """Choose one existing run, preferring original JVSTA to migrated archives.

    Canonical index and raw content_list are alternative representations of the
    same Step 1 records. Never combine detections across competing runs.
    """
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / "artifacts/table-crops/tables_index.json"
        files = ([direct] if direct.is_file() else []) + [
            p for p in sorted(root.rglob("tables_index.json")) if p != direct
        ]
        files += sorted(root.rglob("*_content_list.json"))
        for path in files:
            try:
                payload=load(path)
                if path.name=="tables_index.json":
                    if not isinstance(payload,dict) or not isinstance(payload.get("tables"),list):
                        continue
                    records=[{"page":r.get("page_nr"),"id":r.get("table_id"),
                              "body":r.get("mineru_table_body"),"bbox":r.get("bbox")}
                             for r in payload["tables"]]
                else:
                    if not isinstance(payload,list):
                        continue
                    records=[{"page":r["page_idx"]+1,"id":i,
                              "body":r.get("table_body"),"bbox":r.get("bbox")}
                             for i,r in enumerate(payload) if r.get("type")=="table" and type(r.get("page_idx")) is int]
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                continue
            if records and any(r["body"] for r in records) and any(r["bbox"] for r in records):
                yield path, records


def choose_native(roots):
    # A missing archive is not a detection failure. Never fabricate a score
    # by interpreting absent archival data as failed table extraction.
    return next(source_candidates(roots), (None, []))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench",type=Path,default=Path.home()/"tabulusbench")
    parser.add_argument("--gold",type=Path,default=Path.home()/"tabulus-gold")
    parser.add_argument("--runs",type=Path,default=Path.home()/"tabulus-runs")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    bench,gold,runs=[p.expanduser().resolve() for p in (args.bench,args.gold,args.runs)]
    parent=runs/"evaluation/jvsta/step2-metrics"
    verified=load(parent/"jvsta-verification.json")
    if not (verified.get("gold_fragment_csvs_equal") and verified.get("gold_fragments")==65
            and verified.get("manuscript_rms_matches") and not verified.get("archived_rms_mismatches")):
        raise ValueError("First complete the verified 65-fragment Step 2 evaluation.")
    old_csv=parent/"jvsta-per-paper.csv"
    with old_csv.open(newline="",encoding="utf-8") as handle:
        reader=csv.DictReader(handle);fieldnames=reader.fieldnames;previous=list(reader)
    if len([r for r in previous if r["adapter"] not in ADAPTERS])!=48:
        raise ValueError("Expected 16 original adapters x 3 paper groups.")
    with (bench/"metadata/tables.csv").open(newline="",encoding="utf-8-sig") as handle:
        population=list(csv.DictReader(handle))
    out=parent/"baselines"
    out.mkdir(parents=True,exist_ok=True)
    pairs=[];audit=[];archives={};missing_archives=[]
    for pid,(paper,count) in PAPERS.items():
        local=gold/paper/"step2_table_reconstruction/tables"
        canonical={p.parent.name:p for p in local.glob("*/gold.csv")}
        rows=sorted((r for r in population if r["paper_id"]==pid),key=lambda r:r["table_key"])
        if len(rows)!=count or set(canonical)!={r["table_key"] for r in rows}:
            raise ValueError(f"{paper}: gold fragment identity/count mismatch.")
        source_paper=(bench/rows[0]["gold_table_path"]).resolve().parents[3]
        run_paper=runs/"ALD"/paper
        pdf=existing([run_paper/(paper+".pdf"),source_paper/(pid+".pdf")])
        if pdf is None:
            raise FileNotFoundError(f"Original PDF not found for {paper}")
        native_path,native=choose_native([run_paper/"step1", source_paper/"tabulus_runs/step1/production"])
        archives[paper]={"pdf":str(pdf),"pdf_sha256":content_hash(pdf),
                         "native_archive":str(native_path) if native_path else None,
                         "native_archive_sha256":content_hash(native_path) if native_path else None,
                         "native_table_records":len(native)}
        if native_path is None:
            missing_archives.append(paper)
            print(f"{paper}: no archived MinerU native table bodies found. Will not manufacture scores.",flush=True)
        else:
            print(f"{paper}: native archive {native_path}, {len(native)} records.",flush=True)
        with pymupdf.open(pdf) as doc:
            fragments=[]
            for row in rows:
                key=row["table_key"];page_nr=int(row["page_nr"])
                archive_gold=(bench/row["gold_table_path"]).resolve()
                if not archive_gold.is_relative_to(bench) or read_csv(archive_gold)!=read_csv(canonical[key]):
                    raise ValueError(f"Gold mismatch: {paper}/{key}")
                crop=existing([(bench/row["crop_path"]).resolve(),archive_gold.parent/"crop.png",
                               source_paper/"step1_table_localization/crops"/(key+".png")])
                if crop is None:
                    raise FileNotFoundError(f"Controlled input crop not found: {paper}/{key}")
                if not crop.is_relative_to(bench):
                    raise ValueError(f"Controlled crop escapes archive: {crop}")
                region=locate_crop(doc[page_nr-1],crop)  # fail closed for bad correspondence
                fragments.append((key,page_nr,canonical[key],crop,region))
            eligible=[]
            for r in native:
                try:
                    page_nr=int(r["page"])
                except (TypeError,ValueError):
                    continue
                if not 1<=page_nr<=len(doc):
                    continue
                box=mineru_bbox(r["bbox"],doc[page_nr-1].rect)
                if box is not None:
                    eligible.append((page_nr,box,r))
            archives[paper]["native_records_with_valid_bbox"]=len(eligible)
            if native_path and not eligible:
                missing_archives.append(paper)
                print(f"{paper}: no usable archived native bounding boxes. No native score will be published.",flush=True)
            matches=match_regions([(f[1],f[4].bbox) for f in fragments],
                                  [(r[0],r[1]) for r in eligible],IOU_THRESHOLD)
            for i,(key,page_nr,gold_csv,crop,region) in enumerate(fragments):
                provenance={"paper":paper,"paper_id":pid,"table_key":key,"page_nr":page_nr,
                            "crop":str(crop),"crop_sha256":content_hash(crop),"region":asdict(region),
                            "pdf":str(pdf),"pdf_sha256":archives[paper]["pdf_sha256"]}
                pdf_rows,meta=extract_pdf_grid(doc[page_nr-1],region)
                methods={"pdf-text-layer": (pdf_rows,{"extractor":"PyMuPDF find_tables(strategy=text)",
                         "pymupdf_version":pymupdf.VersionBind,**meta})}
                if native_path and eligible:
                    if i in matches:
                        j,overlap=matches[i];_,box,record=eligible[j]
                        body=record["body"]
                        parsed=parse_native_markdown(body) if body else []
                        grid=parsed[0].rows if len(parsed)==1 else []
                        methods["mineru-native"]=(grid,{"native_id":record["id"],"bbox":box,"iou":overlap,
                              "archive":str(native_path),"archive_sha256":archives[paper]["native_archive_sha256"],
                              "native_table_bodies":len(parsed),"reason":"matched" if grid else "empty_or_multiple_tables"})
                    else:
                        methods["mineru-native"]=([],{"reason":"no_same_page_detection_with_iou_at_least_0.5",
                              "archive":str(native_path),"archive_sha256":archives[paper]["native_archive_sha256"]})
                for adapter,(grid,meta) in methods.items():
                    pred=out/"predictions"/adapter/paper/(key+".csv")
                    pred.parent.mkdir(parents=True,exist_ok=True)
                    # Always write the raw resulting grid, even an empty one.
                    atomic_text(pred,csv_string(grid))
                    info={**provenance,**meta,"adapter":adapter,"prediction":str(pred),
                          "prediction_rows":len(grid),"prediction_columns":max(map(len,grid),default=0)}
                    audit.append(info)
                    pairs.append(FragmentPair(f"{adapter}/{pid}/{key}",GridInput(gold_csv),GridInput(pred),
                                              adapter,"ok",info))
            print(f"{paper}: registered {len(fragments)} crops, native matches {len(matches)}/{count}",flush=True)
    # Do not publish a one-paper native score as a full-corpus comparison.
    if missing_archives:
        pairs=[p for p in pairs if p.group!="mineru-native"]
    result=evaluate_pairs(pairs,metrics=METRICS,workers=args.workers)
    atomic_json(out/"per-fragment.json",result["results"])
    atomic_json(out/"audit.json",{"archives":archives,"matches":audit,"iou_threshold":IOU_THRESHOLD,
                 "missing_native_archives":missing_archives,"inference_rerun":False,
                 "pdf_extraction":"PyMuPDF text strategy, largest candidate area, empty rows and columns omitted",
                 "pdf_version":pymupdf.VersionBind,"gold_fragments":65})
    rows=[]
    for adapter in ADAPTERS:
        records=[r for r in result["results"] if r["group"]==adapter]
        if not records:
            continue
        if len(records)!=65:
            raise ValueError(f"{adapter}: expected 65 fragments, got {len(records)}")
        for paper in (*[p[0] for p in PAPERS.values()],"overall"):
            subset=records if paper=="overall" else [r for r in records if r["provenance"]["paper"]==paper]
            agg=aggregate_grid_results(subset)
            row={"adapter":adapter,"paper":paper,"gold_fragments":len(subset),
                 "scored_fragments":agg["coverage"].get("scored",0)}
            for metric in METRICS:
                for kind in ("macro","micro"):
                    for score in ("precision","recall","f1"):
                        row[f"{metric}_{kind}_{score}"]=agg[kind][metric][score]
            rows.append(row)
            if paper=="overall":
                print(adapter,"scored",row["scored_fragments"],"/65",
                      {m:round(row[f"{m}_macro_f1"],2) for m in METRICS},flush=True)
    all_rows=[r for r in previous if r["adapter"] not in ADAPTERS]+rows
    buffer=io.StringIO(newline="")
    writer=csv.DictWriter(buffer,fieldnames=fieldnames)
    writer.writeheader();writer.writerows(all_rows)
    atomic_text(old_csv,buffer.getvalue())
    flags={"pdf_text_layer_included":True,"native_baseline_included":not missing_archives,
           "missing_native_archives":missing_archives,"native_matching_iou_threshold":IOU_THRESHOLD,
           "gold_fragments":65,"inference_rerun":False}
    atomic_json(out/"baseline-verification.json",flags)
    # Preserve the completed historical RMS verification fields.
    verified.update({"native_baseline_included":not missing_archives,"pdf_text_layer_included":True,
                     "baseline_verification":str(out/"baseline-verification.json")})
    atomic_json(parent/"jvsta-verification.json",verified)
    print(json.dumps(flags,indent=2))
    print("Combined results:",old_csv,flush=True)
    if missing_archives:
        print("Native baseline not completed: genuinely missing archive data. PDF baseline saved; no fake zeros.",flush=True)


if __name__=="__main__":
    main()
