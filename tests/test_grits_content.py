"""GriTS-Con is opt-in and shares the physical-grid evaluation pipeline."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tabulus.evaluation.grits import grits_con, grits_content_statistics
from tabulus.evaluation.grid_scoring import aggregate_grid_results, score_table_grids
from tabulus.evaluation.grid_inputs import FragmentPair, GridInput
from tabulus.evaluation.batch import evaluate_pairs
from tabulus.evaluation.table_reconstruction import evaluate_table_reconstruction


class TestGriTSContent(unittest.TestCase):
    def test_identity_normalization_and_padding(self):
        g = [["  Al₂O₃ ", "Café"], ["TiCl4"]]
        p = [["Al₂O₃", "Cafe\u0301"], ["TiCl4", ""]]
        s = grits_content_statistics(g, p)
        self.assertEqual((s.gold_count, s.predicted_count, s.matched_credit), (4, 4, 4))
        self.assertEqual(s.scores.f1, 1)
        self.assertEqual(s.upper_bound_f1, 1)

    def test_order_and_insertions(self):
        g = [["A", "1"], ["B", "2"]]
        inserted = [["A", "1"], ["Z", "9"], ["B", "2"]]
        s = grits_content_statistics(g, inserted)
        self.assertAlmostEqual(s.scores.f1, 0.8)
        self.assertAlmostEqual(s.scores.precision, 4/6)
        self.assertEqual(s.scores.recall, 1)
        self.assertLess(grits_con(g, g[::-1]).f1, 1)
        self.assertLess(grits_con(g, [list(c) for c in zip(*g)]).f1, 1)

    def test_case_and_duplicate_label_sensitive(self):
        g = [["label", "value"], ["", "ABC"], ["", "XYZ"]]
        p = [["label", "value"], ["", "abc"], ["", "XYZ"]]
        self.assertAlmostEqual(grits_con(g, p).f1, 5/6)
        s = score_table_grids(g, p, metrics=("rms", "exact-mapping", "exact", "grits-con"))
        self.assertEqual(s["metrics"]["rms"]["f1"], 100)
        self.assertAlmostEqual(s["metrics"]["grits-con"]["f1"], 100*5/6)
        self.assertEqual(s["statistics"]["grits-con"]["unit"], "grid_cells")
        self.assertNotIn("grits-con", score_table_grids(g, p)["metrics"])

    def test_empty_and_micro_denominators(self):
        self.assertEqual(grits_con([], []).f1, 1)
        self.assertEqual(grits_con([["x"]], []).f1, 0)
        g = [["a", ""], ["b", ""]]
        a = score_table_grids(g, g, metrics=("grits-con",))
        b = score_table_grids([["y", "z"]], [], metrics=("grits-con",), status="missing")
        result = aggregate_grid_results([a, b])
        self.assertEqual(result["macro"]["grits-con"]["f1"], 50)
        self.assertAlmostEqual(result["micro"]["grits-con"]["f1"], 80)
        self.assertEqual(result["pooled_counts"]["grits-con"]["gold_count"], 6)
        self.assertEqual(result["pooled_counts"]["grits-con"]["predicted_count"], 4)
        self.assertEqual(result["pooled_counts"]["grits-con"]["matched_credit"], 4)

    def test_single_pair_and_batch(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, p = root/"gold.csv", root/"pred.csv"
            for path, rows in [(g, [["a", "1"], ["b", "2"]]), (p, [["a", "1"], ["x", "9"], ["b", "2"]])]:
                with path.open("w", encoding="utf-8", newline="") as handle:
                    csv.writer(handle).writerows(rows)
            single = evaluate_table_reconstruction(g, p, metric="grits-con").to_dict()
            self.assertAlmostEqual(single["f1"], 80)
            self.assertNotIn("text_threshold", single)
            self.assertEqual(single["statistics"]["matched_credit"], 4)
            pairs = [FragmentPair("one", GridInput(g), GridInput(p)), FragmentPair("two", GridInput(g), None)]
            out = root/"report"
            result = evaluate_pairs(pairs, metrics=("grits-con", "exact"), output_dir=out)
            self.assertAlmostEqual(result["aggregate"]["macro"]["grits-con"]["f1"], 40)
            self.assertAlmostEqual(result["aggregate"]["micro"]["grits-con"]["f1"], 100*8/14)
            self.assertEqual(json.loads((out/"summary.json").read_text())["aggregate"], result["aggregate"])
            resumed = evaluate_pairs(pairs, metrics=("grits-con", "exact"), output_dir=out, resume=True)
            self.assertEqual(result["aggregate"], resumed["aggregate"])

    def test_cli_selects_metric(self):
        from tabulus import cli
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, p, output = root/"g.csv", root/"p.csv", root/"result.json"
            g.write_text("x,y\na,b\n", encoding="utf-8")
            p.write_text("x,y\na,b\n", encoding="utf-8")
            with patch("sys.argv", ["tabulus", "evaluate-table-reconstruction", "--gold", str(g),
                                    "--prediction", str(p), "--metric", "grits-con", "--out", str(output)]):
                cli.main()
            self.assertEqual(json.loads(output.read_text())["f1"], 100)


if __name__ == "__main__":
    unittest.main()
