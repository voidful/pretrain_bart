import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_preprocessing import cached_rows, main, noisy


class TestPairs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lines = ["哈囉囉。", "again again, please.", 'He said "hi".', "  spaces   "]
        self.src = self.root / "短 文.txt"
        self.src.write_text("\n\n".join(self.lines), encoding="utf-8-sig")
        self.args = ["--data", str(self.src), "--output_name", str(self.root / "pairs")]

    def test_preview(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(self.args + ["--preview", "4", "--mask_prob", "0", "--no-shuffle"])
        pairs = [json.loads(row) for row in stdout.getvalue().splitlines()]
        self.assertEqual([r["target_sent"] for r in pairs], self.lines)
        self.assertEqual([r["input_sent"] for r in pairs], self.lines)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_insertions_terminate(self):
        pair = noisy((1, "abc abc"), seed=0, mask="<mask>", probability=1, mean=0, shuffle=False)
        self.assertEqual(pair["input_sent"], "<mask>abc <mask>abc")

    def test_span_is_replaced_once(self):
        pair = noisy((1, "hi hi!"), seed=0, mask="[M]", probability=1, mean=1000, shuffle=False)
        self.assertEqual(pair, {"input_sent": "[M]", "target_sent": "hi hi!"})

    def test_csv_and_guard(self):
        main(self.args + ["--csv-only"])
        dest = self.root / "pairs_bart.csv"
        original = dest.read_bytes()
        with dest.open(encoding="utf-8", newline="") as source:
            self.assertEqual([row[1] for row in csv.reader(source)], self.lines)
        with self.assertRaisesRegex(SystemExit, "refusing to replace"):
            main(self.args + ["--csv-only"])
        self.assertEqual(dest.read_bytes(), original)
        self.assertFalse((self.root / "pairs_cache").exists())

    def test_malformed_csv(self):
        for line in ("missing field", "x,y,z", "x, ", '"unclosed'):
            self.src.write_text("good,target\n" + line, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV .*2"):
                list(cached_rows(self.src))

    def test_workers_preserve_seed_and_order(self):
        self.src.write_text("中英。A test! 1.35. Again.\n" * 131, encoding="utf-8")
        for workers in ("1", "2"):
            main(["--data", str(self.src), "--csv-only", "--worker", workers,
                  "--seed", "43", "--output_name", str(self.root / workers)])
        self.assertEqual((self.root / "1_bart.csv").read_bytes(), (self.root / "2_bart.csv").read_bytes())
        self.assertGreater(len(set((self.root / "1_bart.csv").read_bytes().splitlines())), 1)

    def test_empty_and_invalid_arguments(self):
        self.src.write_text("  \n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "nonblank"):
            main(self.args)
        with contextlib.redirect_stderr(io.StringIO()):
            for flag, value in [("--worker", "0"), ("--mask_prob", "2"), ("--poisson_lam", "-1")]:
                with self.assertRaises(SystemExit):
                    main(self.args + [flag, value])

    def test_shuffle_preserves_punctuation_and_decimals(self):
        original = "Pay 12.45. Thanks!"
        sample = noisy((0, original), seed=1, mask="x", probability=0, mean=3, shuffle=True)
        self.assertEqual(sample["target_sent"], original)
        self.assertIn(sample["input_sent"], [original, "Thanks! Pay 12.45."])
