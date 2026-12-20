import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_experiments


class RunExperimentsTests(unittest.TestCase):
    def test_run_all_contains_expected_sections(self):
        result = run_experiments.run_all((0, 1), "all")
        self.assertEqual(result["seeds"], [0, 1])
        self.assertIn("tnr_capacity", result)
        self.assertIn("tnr_gating", result)
        self.assertIn("tnm_prediction", result)
        self.assertIn("tnm_forgetting", result)
        self.assertEqual(result["tnr_gating"]["protected_accuracy_mean"], 1.0)
        self.assertGreater(result["tnm_prediction"]["accuracy_mean"], 0.9)

    def test_task_filter_only_runs_selected_module(self):
        tnr_only = run_experiments.run_all((0,), "tnr")
        self.assertIn("tnr_capacity", tnr_only)
        self.assertNotIn("tnm_prediction", tnr_only)
        tnm_only = run_experiments.run_all((0,), "tnm")
        self.assertIn("tnm_prediction", tnm_only)
        self.assertNotIn("tnr_capacity", tnm_only)

    def test_render_markdown_has_tables_and_scope(self):
        markdown = run_experiments.render_markdown(run_experiments.run_all((0,), "all"))
        self.assertIn("TNR task 1", markdown)
        self.assertIn("TNM task 2", markdown)
        self.assertIn("Scope limit", markdown)
        self.assertIn("seeds", markdown.lower())

    def test_cli_writes_deterministic_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "out.json"
            md_path = Path(tmp) / "out.md"
            args = [
                "--task",
                "all",
                "--seed",
                "0",
                "--json-out",
                str(json_path),
                "--md-out",
                str(md_path),
                "--quiet",
            ]
            self.assertEqual(run_experiments.main(args), 0)
            first = json_path.read_text(encoding="utf-8")
            self.assertEqual(run_experiments.main(args), 0)
            self.assertEqual(json_path.read_text(encoding="utf-8"), first)
            parsed = json.loads(first)
            self.assertEqual(parsed["seeds"], [0])
            self.assertIn("TNR / TNM experiment results", md_path.read_text(encoding="utf-8"))

    def test_render_digest_keeps_key_numbers(self):
        digest = run_experiments.render_digest(run_experiments.run_all((0,), "all"))
        self.assertIn("TNR capacity", digest)
        self.assertIn("recall", digest)
        self.assertIn("1.000", digest)
        self.assertIn("TNM prediction", digest)
        self.assertIn("0.0417", digest)
        self.assertNotIn("| slots |", digest)
        self.assertLess(len(digest.splitlines()), 10)

    def test_cli_format_digest_and_json_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = [
                "--task",
                "tnr",
                "--seed",
                "0",
                "--json-out",
                str(Path(tmp) / "out.json"),
                "--md-out",
                str(Path(tmp) / "out.md"),
            ]
            imports = __import__("contextlib").redirect_stdout
            import io

            digest_buf = io.StringIO()
            with imports(digest_buf):
                self.assertEqual(run_experiments.main(base + ["--format", "digest"]), 0)
            digest = digest_buf.getvalue()
            self.assertIn("TNR/TNM digest", digest)
            self.assertIn("TNR gating", digest)
            self.assertNotIn("# TNR / TNM experiment results", digest)
            self.assertNotIn("\x1b[", digest)

            json_buf = io.StringIO()
            with imports(json_buf):
                self.assertEqual(run_experiments.main(base + ["--format", "json"]), 0)
            text = json_buf.getvalue()
            parsed = json.loads(text[: text.rindex("}") + 1])
            self.assertEqual(parsed["seeds"], [0])
            self.assertIn("tnr_capacity", parsed)

    def test_render_digest_color_wraps_labels_and_keeps_plain_text(self):
        result = run_experiments.run_all((0,), "all")
        plain = run_experiments.render_digest(result)
        colored = run_experiments.render_digest(result, color=True)
        self.assertIn("\x1b[1;36m", colored)
        self.assertNotIn("\x1b[", plain)
        stripped = re.sub(r"\x1b\[[0-9;]*m", "", colored)
        self.assertEqual(stripped, plain)

    def test_negative_seed_names_the_fix(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            run_experiments.main(["--seed", "-1"])
        self.assertEqual(caught.exception.code, 2)
        message = err.getvalue()
        self.assertIn("seed must be 0 or greater", message)
        self.assertIn("try --seed 3", message)

    def test_unwritable_output_returns_2_with_fix_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = run_experiments.main(
                    [
                        "--task",
                        "tnr",
                        "--seed",
                        "0",
                        "--quiet",
                        "--json-out",
                        tmp,
                        "--md-out",
                        str(Path(tmp) / "out.md"),
                    ]
                )
            self.assertEqual(code, 2)
            message = err.getvalue()
            self.assertIn("cannot write results", message)
            self.assertIn("fix:", message)
            self.assertIn("--json-out", message)

    def test_help_lists_examples_and_flags(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            run_experiments.main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        text = out.getvalue()
        self.assertIn("Examples:", text)
        self.assertIn("--format digest", text)
        self.assertIn("--no-color", text)

    def test_repeated_runs_match_committed_results(self):
        committed = Path(__file__).resolve().parents[1] / "results.json"
        fresh = run_experiments.run_all(run_experiments.DEFAULT_SEEDS, "all")
        self.assertEqual(json.loads(committed.read_text(encoding="utf-8")), fresh)


if __name__ == "__main__":
    unittest.main()
