"""配布ディレクトリ内で python -m unittest を実行する。"""

import tempfile
import unittest
from pathlib import Path

import demo
import guard
import prepare


class ShowcaseTest(unittest.TestCase):
    def test_ranking(self):
        for enabled, expected in [(False, "ABCD"), (True, "ACBD")]:
            order = demo.rerank(demo.EXAMPLE, enabled)
            self.assertEqual("".join(name for name, _ in order), expected)

    def test_bonus_limits(self):
        rows = [demo.Candidate("A", 0, 3, 5), demo.Candidate("B", 0, 1, float("nan"))]
        old = demo.rerank(rows, False)
        new = demo.rerank(rows, True)
        self.assertAlmostEqual(new[0][1] - old[0][1], 0.62)
        self.assertEqual(old[1], new[1])

    def test_reject_unknown_notebook(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.ipynb"
            output = Path(folder) / "output.ipynb"
            source.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                prepare.prepare(source, output)
            self.assertFalse(output.exists())

    def test_rollback(self):
        header = b"molecule_id,smiles\n"
        before = header + b"1,A;B;C\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "submission.csv"
            for row in [b"1,B;A;C", b"1,A;C;C", b"2,A;B;C"]:
                path.write_bytes(header + row)
                with self.assertRaises(ValueError):
                    guard.check_fusion(before, path, False)
                self.assertEqual(path.read_bytes(), before)
            after = header + b"1,A;C;B\n"
            path.write_bytes(after)
            guard.check_fusion(before, path, False)
            self.assertEqual(path.read_bytes(), after)
