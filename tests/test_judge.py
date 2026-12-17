"""CPU-only tests using disposable databases and no model downloads."""

from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from judge import Judge


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "db folder"
        for name, values in [("toy", [(2, "x"), (1, "y"), (1, None)]),
                             ("other", [(7, "z")])]:
            folder = cls.root / name
            folder.mkdir(parents=True)
            db = sqlite3.connect(folder / (name + ".sqlite"))
            with db:
                db.execute("create table t(n integer, s text)")
                db.executemany("insert into t values (?, ?)", values)
            db.close()
        cls.judge = Judge(cls.root)
        cls.addClassCleanup(cls.judge.close)

    def test_duplicates_columns_nulls_and_order(self):
        compare = self.judge.score
        gold = "select n from t"
        self.assertTrue(compare("toy", gold, "select n from t order by n")["correct"])
        self.assertFalse(compare("toy", gold, "select distinct n from t")["correct"])
        self.assertFalse(compare("toy", "select n,s from t", "select s,n from t")["correct"])
        self.assertFalse(compare("toy", "select s from t", "select coalesce(s,'') from t")["correct"])
        self.assertFalse(compare("toy", gold + " order /* gap */ by n",
                                 gold + " order by n desc")["correct"])

    def test_order_by_in_nested_sql_and_literals(self):
        compare = self.judge.score
        gold = "with a as (select n from t order by n) select n from a"
        pred = "select n from t order by n desc"
        self.assertTrue(compare("toy", gold, pred)["correct"])
        gold = "select n as [order by] from t where 'order by' <> '' -- order by n"
        self.assertTrue(compare("toy", gold, pred)["correct"])
        gold = "select n from t where '(' <> '' order\nby n"
        self.assertFalse(compare("toy", gold, pred)["correct"])

    def test_non_utf8_text_is_preserved(self):
        gold = "select cast(x'ff' as text)"
        self.assertTrue(self.judge.score("toy", gold, gold)["correct"])
        self.assertFalse(self.judge.score("toy", gold, "select cast(x'fe' as text)")["correct"])

    def test_empty_and_arity(self):
        gold = "select n from t where 0"
        output = self.judge.score("toy", gold, "select s from t where 0")
        self.assertTrue(output["both_empty"])
        self.assertTrue(output["correct"])
        output = self.judge.score("toy", gold, "select n,s from t where 0")
        self.assertTrue(output["both_empty"])
        self.assertFalse(output["correct"])

    def test_single_fence_and_no_explanation(self):
        gold = "select count(*) from t"
        self.assertEqual(self.judge.score("toy", gold, "  ```SQL\nselect 3;\n``` "),
                         dict(correct=True, error="", sql="select 3;", both_empty=False))
        self.assertEqual(self.judge.score("toy", gold, "  ")["error"], "empty")
        self.assertFalse(self.judge.score("toy", gold, "Here is the SQL: select 3")["correct"])
        self.assertFalse(self.judge.score("toy", gold, "select 3; extra")["correct"])

    def test_writes_extensions_and_invalid_statements(self):
        gold = "select count(*) from t"
        for sql, error in [
            ("delete from t", "not_query"),
            ("pragma query_only=off", "not_query"),
            ("attach ':memory:' as other", "not_query"),
            ("with a as (select 1) delete from t", "forbidden"),
            ("select load_extension('nope')", "forbidden"),
            ("select 3; select 3;", "multiple_statements"),
            ("select not_a_column from t", "sql_error"),
            ("select 2", "wrong_result"),
        ]:
            with self.subTest(sql=sql):
                out = self.judge.score("toy", gold, sql)
                self.assertIs(out["correct"], False)
                self.assertEqual(out["error"], error)
        self.assertTrue(self.judge.score("toy", gold, "select 3")["correct"])

    def test_reference_errors_and_db_switch(self):
        gold = "select count(*) from t"
        for db, ref in [("toy", "select bad from t"), ("missing", gold), ("../toy", gold)]:
            out = self.judge.score(db, ref, "select 3")
            self.assertIsNone(out["correct"])
            self.assertTrue(out["error"].startswith("reference_"))
        self.assertTrue(self.judge.score("toy", gold, "select 3")["correct"])
        self.assertTrue(self.judge.score("other", gold, "select 1")["correct"])
        self.assertTrue(self.judge.score("toy", gold, "select 3")["correct"])

    def test_per_query_limits_and_recovery(self):
        loop = ("with recursive c(n) as (select 1 union all select n+1 from c) "
                "select count(*) from c")
        with Judge(self.root, timeout=0.05, max_rows=2) as j:
            self.assertEqual(j.score("toy", "select 1", loop)["error"], "timeout")
            self.assertEqual(j.score("toy", "select 1", "select * from t")["error"], "row_limit")
            self.assertEqual(j.score("toy", "select n from t", "select 1")["error"],
                             "reference_row_limit")
            self.assertTrue(j.score("toy", "select 1", "select 1")["correct"])

    @unittest.skipUnless(sys.platform == "linux", "Linux worker limits")
    def test_network_filter(self):
        # A fresh Python process avoids imposing the worker's limits on tests.
        code = """
import socket, resource
from judge import _restrict_worker
_restrict_worker(512)
assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 512 * 1024 * 1024
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise AssertionError('unexpected socket access')
"""
        subprocess.run([sys.executable, "-c", code], check=True,
                       cwd=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    unittest.main()
