"""No downloads. Verify orchestration with generated SQL, not a trained model."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from design import treatments
from judge import Judge
from report import report
from run import Experiment


class FixtureEngine:
    def __init__(self):
        self.calls = 0
        self.branches = []

    def load(self, public=None, private=None):
        self.parent = public.name if public else "G0"
        self.private = private

    def lengths(self, row):
        return (6, 3)

    def train(self, rows, out, seed, epochs):
        assert self.private is None
        self.branches.append((self.parent, out.name, [r["qid"] for r in rows]))
        return dict(seed=seed, epochs=epochs, steps=len(rows)//32)

    def generate(self, rows, seed):
        self.calls += 1
        return [dict(text="SELECT 1" if r["easy"] else "SELECT 2",
                     prompt_tokens=6, output_tokens=2) for r in rows]


def fixture(root):
    for i in range(2):
        db = root/"database"/f"d{i}"
        db.mkdir(parents=True)
        with contextlib.closing(sqlite3.connect(db/f"d{i}.sqlite")) as conn:
            conn.execute("CREATE TABLE points (id INTEGER)")
    for split, size in [("P", 1024), ("V", 8), ("S", 768), ("T", 10)]:
        with (root/(split+".jsonl")).open("w", encoding="utf-8") as f:
            for i in range(size):
                row = dict(qid=split+str(i), db_id="d"+str(i%2), prompt="one",
                           query="SELECT 1", easy=i%4 < 2)
                print(json.dumps(row), file=f)


class PipelineTest(unittest.TestCase):
    def test_no_false_difficulty_from_ties(self):
        rows = [dict(qid=str(i), db_id="same") for i in range(96)]
        with self.assertRaisesRegex(ValueError, "strictly ordered pairs"):
            treatments(rows, {r["qid"]: .5 for r in rows}, {}, 32, 17)

    def test_pilot_and_resume(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            p = Path(d)
            fixture(p)
            # Pilot has no access to the held-out split.
            (p/"T.jsonl").rename(p/"heldout.jsonl")
            a = argparse.Namespace(mode="pilot", model="fixture", max_length=512,
                                   data=p, batch=64, public_epochs=1, out=p/"out")
            with Judge(p/"database") as judge:
                engine = FixtureEngine()
                Experiment(a, engine, judge).run()
                self.assertGreater(engine.calls, 0)
                self.assertEqual([b[:2] for b in engine.branches],
                                 [("G0", "A0-17"), ("G0", "GE-17"), ("GE-17", "AE-17"),
                                  ("G0", "GH-17"), ("GH-17", "AH-17")])
                self.assertEqual(engine.branches[0][2], engine.branches[2][2])
                self.assertEqual(engine.branches[0][2], engine.branches[4][2])
                first = (a.out/"evaluation.csv").read_bytes()
                resumed = FixtureEngine()
                Experiment(a, resumed, judge).run()
                self.assertEqual(resumed.calls, 0)
                self.assertFalse(resumed.branches)
                self.assertEqual(first, (a.out/"evaluation.csv").read_bytes())
            report(a.out, bootstrap=20)
            with (a.out/"metrics.csv").open(encoding="utf-8") as f:
                table = {r["metric"]: r for r in csv.DictReader(f) if r["seed"] == "mean"}
            self.assertEqual(float(table["M_0"]["estimate"]), 50.)
            self.assertEqual(float(table["delta_D_H_minus_E"]["estimate"]), 0.)
            self.assertTrue((a.out/"direction.csv").exists())


if __name__ == "__main__":
    unittest.main()
