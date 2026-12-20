import json
from pathlib import Path

import pymupdf
from tabulus.bibliography.models import Bibliography, BibliographyEntry
from tabulus.bibliography.printed_labels import write_labelled_bibliography
from tabulus.reference_matching.matching import match_reference_value
from tabulus.resolved_export import export_resolved_csvs


def test_printed_label_gap_preserved(tmp_path):
    pdf = tmp_path / "sample.pdf"
    texts = ["Smith J. Surface studies. 1990.",
             "Jones A. Film growth. 1991.",
             "Brown B. Atomic layers. 1992."]
    with pymupdf.open() as doc:
        page = doc.new_page()
        for label, raw in enumerate(texts, 1):
            page.insert_text((60, 60 + 20 * label), f"({label}) {raw}", fontsize=11)
        doc.save(pdf)
    bibliography = Bibliography("grobid", (
        BibliographyEntry(1, texts[0], "", "grobid"),
        BibliographyEntry(2, texts[2], "", "grobid"),
    ))
    out = tmp_path / "bibliography.json"
    write_labelled_bibliography(pdf, bibliography, out)
    data = json.loads(out.read_text())
    assert [r["index"] for r in data["entries"]] == [1, 3]
    assert [r["original_grobid_index"] for r in data["entries"]] == [1, 2]
    assert data["printed_label_max"] == 3
    assert (tmp_path / "grobid_bibliography.json").is_file()
    assert (tmp_path / "label_alignment.json").is_file()


def test_citation_range_limit_is_not_a_bibliography_limit():
    refs = tuple(BibliographyEntry(i, f"Ref {i}", "", "grobid")
                 for i in [3, 999, 1000, 1001, 1200, 2390])
    assert match_reference_value("[1000-1001]", refs, max_reference_index=2390).matched_reference_indices == (1000, 1001)
    r = match_reference_value("10871088–1097, 3", refs, max_reference_index=2390)
    assert r.matched_reference_indices == (3,)
    assert any(x.startswith("rejected_range:") for x in r.unmatched_tokens)
    assert not match_reference_value("1–1000", refs, max_reference_index=2390).found


def test_empty_export_to_explicit_output(tmp_path):
    m = tmp_path / "reference_matches.json"
    r = tmp_path / "reference_resolution.json"
    m.write_text(json.dumps({"matched_tables": []}))
    r.write_text(json.dumps({"entries": []}))
    out = tmp_path / "out"
    export_resolved_csvs(m, r, output_dir=out)
    manifest = json.loads((out / "resolved_tables.json").read_text())
    assert manifest["tables"] == []
    assert manifest["tables_exported"] == 0
