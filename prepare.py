"""Prepare Spider splits, prompts, and read-only evaluation inputs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import zipfile

import pyarrow.parquet as pq
import requests

BASE = "https://huggingface.co/datasets/xlangai/spider/resolve/main/spider/"
MIRROR = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"


def download(url, dest):
    if dest.exists():
        return
    print("Downloading", dest, flush=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        with temp.open("wb") as handle:
            for b in r.iter_content(1024 * 1024):
                handle.write(b)
    temp.replace(dest)


def split_data(train, val):
    counts = Counter(r["db_id"] for r in train)
    ids = sorted(counts, key=lambda db: (-counts[db], db))
    rng, split = random.Random(20261217), {}
    for i in range(0, len(ids), 7):
        labels = list("PPPPSSV")
        rng.shuffle(labels)
        split.update(zip(ids[i:i+7], labels))
    if set(ids).intersection(r["db_id"] for r in val):
        raise ValueError("A validation DB occurs in training")
    out = {k: [] for k in "PSVT"}
    seen = set()
    for source, rows in [("train", train), ("validation", val)]:
        for i, r in enumerate(rows):
            key = (r["db_id"], r["question"], r["query"])
            if key in seen:
                continue
            seen.add(key)
            k = split[r["db_id"]] if source == "train" else "T"
            out[k].append(dict(r, qid=f"{source}-{i:05d}", split=k))
    return out


def find_root(path):
    if (path / "tables.json").is_file() and (path / "database").is_dir():
        return path
    choices = [x.parent for x in path.rglob("tables.json")
               if (x.parent / "database").is_dir() and "__MACOSX" not in x.parts]
    if len(choices) != 1:
        raise ValueError("Pass --spider-root pointing to tables.json and database/")
    return choices[0]


def stage_databases(target, names, source):
    # Copy only the requested files. Never unpack arbitrary paths from an archive.
    wanted = {"tables.json"} | {f"database/{d}/{d}.sqlite" for d in names}
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", d) for d in names):
        raise ValueError("Unexpected Spider DB name")
    if source.is_dir():
        base = find_root(source)
        for rel in sorted(wanted):
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if (base / rel).resolve() != dest.resolve():
                shutil.copyfile(base / rel, dest)
    else:
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                parts = PurePosixPath(entry.filename).parts
                if not parts or "__MACOSX" in parts or entry.is_dir():
                    continue
                rel = "tables.json" if parts[-1] == "tables.json" else "/".join(parts[-3:])
                if rel not in wanted:
                    continue
                if entry.file_size > 512 * 1024**2:
                    raise ValueError("Unexpectedly large database")
                dest = target / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
    for d in sorted(names):
        db = target / "database" / d / (d + ".sqlite")
        with db.open("rb") as handle:
            if handle.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Invalid SQLite file {db}")


def schema_text(item):
    tables = item["table_names_original"]
    columns = item["column_names_original"]
    fields = [[] for _ in tables]
    keys = set(item["primary_keys"])
    for j, ((i, name), kind) in enumerate(zip(columns, item["column_types"])):
        if i >= 0:
            fields[i].append(f"{name} {kind}" + (" PK" if j in keys else ""))
    def col(j):
        i, name = columns[j]
        return tables[i] + "." + name
    text = [f"{table}({', '.join(cols)})" for table, cols in zip(tables, fields)]
    text += [f"FK {col(a)} = {col(b)}" for a, b in item["foreign_keys"]]
    return "\n".join(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    db = ap.add_mutually_exclusive_group()
    db.add_argument("--spider-root", type=Path, help="Official Spider folder or ZIP")
    db.add_argument("--download-db", action="store_true", help="Use the third-party SQLite archive mirror")
    args = ap.parse_args()
    root = args.data
    root.mkdir(exist_ok=True, parents=True)
    def read(part):
        name = f"{part}-00000-of-00001.parquet"
        download(BASE + name, root / name)
        return pq.read_table(root / name, columns=["db_id", "question", "query"]).to_pylist()
    sets = split_data(read("train"), read("validation"))
    names = {r["db_id"] for rows in sets.values() for r in rows}
    source = args.spider_root or root
    if args.download_db:
        source = root / "spider_data.zip"
        download(MIRROR, source)
    stage_databases(root, names, source)
    schemas = {x["db_id"]: schema_text(x)
               for x in json.loads((root / "tables.json").read_text(encoding="utf-8"))}
    with (root / "splits.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "db_id", "split"])
        for k, rows in sets.items():
            print(k, len(rows), "questions,", len({r["db_id"] for r in rows}), "databases")
            with (root / f"{k}.jsonl").open("w", encoding="utf-8") as stream:
                for r in rows:
                    w.writerow([r["qid"], r["db_id"], k])
                    r["prompt"] = ("Given the SQLite schema below, write one read-only SQLite query "
                                   "that answers the question. Return only the SQL query, including literal values."
                                   f"\nSchema:\n{schemas[r['db_id']]}\nQuestion:\n{r['question']}")
                    print(json.dumps(r, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
