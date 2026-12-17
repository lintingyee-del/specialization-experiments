"""Read-only execution accuracy for Spider, with a separate SQLite worker.

Use one Judge per scoring thread and point it at a *local*, static copy of
database/<db_id>/<db_id>.sqlite. No result rows leave the child. On Linux
the worker also needs the system libseccomp2 library for its network filter.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time


_FENCE = re.compile(r"```(?:sqlite|sql)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S)
_TOKENS = re.compile(
    r"""--[^\n]*|/\*.*?(?:\*/|\Z)|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`"""
    r"""|\[[^\]]*\]|[\w$]+|\S""", re.S
)
_MAX_SQL_BYTES = 65536


def _outer_tokens(sql):
    depth = 0
    for match in _TOKENS.finditer(sql):
        token = match.group()
        if token.startswith(("--", "/*")):
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0:
            yield token.upper()


def _ordered(sql):
    previous = None
    for token in _outer_tokens(sql):
        if token == "BY" and previous == "ORDER":
            return True
        previous = token
    return False


def _restrict_worker(memory_mb):
    if sys.platform != "linux":
        return  # Non-Linux development tests use SQLite limits only.
    import ctypes as c
    import errno
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = memory_mb * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    # No sockets are inherited. Block new sockets and network operations at
    # the syscall boundary, including operations from C extensions.
    sec = c.CDLL("libseccomp.so.2")
    sec.seccomp_init.argtypes = (c.c_uint32,)
    sec.seccomp_init.restype = c.c_void_p
    sec.seccomp_release.argtypes = (c.c_void_p,)
    sec.seccomp_release.restype = None
    sec.seccomp_rule_add.argtypes = (c.c_void_p, c.c_uint32, c.c_int, c.c_uint)
    sec.seccomp_load.argtypes = (c.c_void_p,)
    sec.seccomp_syscall_resolve_name.argtypes = (c.c_char_p,)
    ctx = sec.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Cannot allocate seccomp context")
    try:
        for name in (b"socket", b"connect", b"bind", b"listen", b"accept",
                     b"accept4", b"sendto", b"sendmsg", b"sendmmsg"):
            number = sec.seccomp_syscall_resolve_name(name)
            deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
            if number < 0 or sec.seccomp_rule_add(ctx, deny, number, 0) != 0:
                raise RuntimeError(f"Cannot restrict {name!r} in SQLite worker")
        if sec.seccomp_load(ctx) != 0:
            raise RuntimeError("Could not install SQLite worker network filter")
    finally:
        sec.seccomp_release(ctx)


_FUNCTIONS = frozenset("""
    abs avg ceil ceiling char coalesce concat concat_ws count cume_dist current_date
    current_time current_timestamp date datetime dense_rank exp first_value floor
    format glob group_concat hex ifnull iif instr julianday lag last_value lead length
    like likelihood likely ln log log10 log2 lower ltrim max min mod nth_value ntile
    nullif octet_length percent_rank pow power printf quote rank replace round
    row_number rtrim sign sqrt strftime string_agg substr substring sum time timediff
    total trim typeof unicode unixepoch unlikely upper
""".split())


def _authorize(action, first, second, _db, _source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in _FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _open(root, db_id, memory_mb):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
        raise ValueError("bad_database_id")
    path = (root / db_id / (db_id + ".sqlite")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("missing_database")
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0)
    # Some Spider text cells contain legacy non-UTF-8 bytes. Preserve them
    # losslessly for equality checks inside this process, distinct from BLOBs.
    db.text_factory = lambda raw: raw.decode("utf-8", errors="surrogateescape")
    if hasattr(db, "enable_load_extension"):
        db.enable_load_extension(False)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute(f"PRAGMA hard_heap_limit={memory_mb * 1024 * 1024 // 2}")
    db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, _MAX_SQL_BYTES)
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 * 1024 * 1024)
    db.set_authorizer(_authorize)
    return db


def _run(db, sql, ordered, max_rows, timeout):
    if not sql:
        raise ValueError("empty")
    if len(sql.encode("utf-8")) > _MAX_SQL_BYTES:
        raise ValueError("sql_length_limit")
    if next(_outer_tokens(sql), "") not in ("SELECT", "WITH", "VALUES"):
        raise ValueError("not_query")
    deadline = time.monotonic() + timeout
    db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)
    try:
        cursor = db.execute(sql)
        if cursor.description is None:
            raise ValueError("not_query")
        rows = [] if ordered else Counter()
        for i, row in enumerate(cursor):
            if i >= max_rows:
                raise ValueError("row_limit")
            if ordered:
                rows.append(row)
            else:
                rows[row] += 1
        if time.monotonic() >= deadline:
            raise ValueError("timeout")
        return len(cursor.description), rows
    finally:
        db.set_progress_handler(None, 0)


def _sqlite_error(exc):
    detail = str(exc).lower()
    if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
        return "timeout"
    if "one statement" in detail:
        return "multiple_statements"
    if "not authorized" in detail or "prohibited" in detail:
        return "forbidden"
    if "too big" in detail:
        return "value_limit"
    return "sql_error"


def _worker(root, timeout, max_rows, memory_mb):
    _restrict_worker(memory_mb)
    db = db_id = reference = None
    ordered = False
    print("ready", flush=True)
    for line in sys.stdin:
        new_id, sql = json.loads(line)
        error, both_empty = "", False
        try:
            if new_id is not None:
                reference = None
                if db_id != new_id:
                    if db is not None:
                        db.close()
                    db = db_id = None
                    db = _open(root, new_id, memory_mb)
                    db_id = new_id
                ordered = _ordered(sql)
                reference = _run(db, sql, ordered, max_rows, timeout)
            else:
                result = _run(db, sql, ordered, max_rows, timeout)
                both_empty = not reference[1] and not result[1]
                if reference != result:
                    error = "wrong_result"
                del result
        except MemoryError:
            error = "memory_limit"
        except sqlite3.Error as exc:
            error = _sqlite_error(exc)
        except UnicodeError:
            error = "encoding_error"
        except ValueError as exc:
            error = str(exc)
        print(json.dumps([error, both_empty]), flush=True)
    if db is not None:
        db.close()


def _read_pipe(pipe, replies):
    try:
        for line in pipe:
            replies.put(line)
    finally:
        replies.put(None)


class Judge:
    """Stream scores. A failing reference yields correct=None, never False.

    Repeated samples for the same question reuse the reference result. An
    independent parent deadline also covers calls that never reach SQLite's
    progress handler. A killed child is recreated on the next question.
    """

    def __init__(self, database_dir, timeout=5, max_rows=100_000, memory_mb=512):
        self.root = Path(database_dir).resolve()
        self.timeout = float(timeout)
        self.max_rows, self.memory_mb = int(max_rows), int(memory_mb)
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.max_rows < 1 or self.memory_mb < 64:
            raise ValueError("Need positive timeout, positive max_rows, memory_mb >= 64")
        self._proc = self._last = None

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *_):
        self.close()

    def _start(self):
        if self._proc is not None:
            return
        self._replies = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--worker",
             str(self.root), str(self.timeout), str(self.max_rows), str(self.memory_mb)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True,
            text=True, encoding="ascii",
        )
        self._thread = threading.Thread(target=_read_pipe, daemon=True,
                                        args=(self._proc.stdout, self._replies))
        self._thread.start()
        try:
            if (self._replies.get(timeout=15) or "").strip() != "ready":
                raise RuntimeError("SQLite worker failed to start. Check stderr and Linux libseccomp2.")
        except BaseException:
            self.close()
            raise

    def close(self):
        proc = self._proc
        self._last = self._proc = None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            self._thread.join()
            proc.stdin.close()
            proc.stdout.close()

    def _request(self, db_id, sql):
        self._start()
        try:
            self._proc.stdin.write(json.dumps([db_id, sql]) + "\n")
            self._proc.stdin.flush()
            reply = self._replies.get(timeout=self.timeout + 0.25)
        except queue.Empty:
            self.close()
            return "timeout", False
        except BrokenPipeError:
            reply = None
        if reply is None:
            self.close()
            raise RuntimeError("SQLite worker exited unexpectedly. Retry the batch after checking stderr.")
        error, both_empty = json.loads(reply)
        if error == "memory_limit":
            self.close()
        return error, both_empty

    def score(self, db_id: str, gold: str, generated: str) -> dict:
        sql = generated.strip()
        fence = _FENCE.fullmatch(sql)
        if fence:
            sql = fence.group(1).strip()
        if not isinstance(db_id, str):
            raise TypeError("db_id must be a string")
        if self._last != (db_id, gold):
            self._last = None
            error, _ = self._request(db_id, gold.strip())
            if error:
                return dict(correct=None, error="reference_" + error, sql=sql, both_empty=False)
            self._last = (db_id, gold)
        error, both_empty = self._request(None, sql)
        return dict(correct=not error, error=error, sql=sql, both_empty=both_empty)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    _worker(Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
