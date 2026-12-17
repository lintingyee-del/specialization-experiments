"""One-GPU runner for the Spider upgrade experiment. See README.md."""
import argparse
import csv
import gzip
import importlib.metadata
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from design import sample_dev, treatments
from engine import Engine
from judge import Judge

STATES = ["G0", "A0", "GE", "AE", "GH", "AH", "GU", "AU"]
STREAMS = ["pick", "group", "score", "dev"]


def read(root, split):
    with (root / f"{split}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def write_json(path, value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def check_sql(args):
    with Judge(args.data / "database") as judge:
        for split in ("PSVT" if args.all_splits else "V"):
            rows = read(args.data, split)
            if not args.all_splits:
                rows = sample_dev(rows, 32)
            invalid = []
            for row in sorted(rows, key=lambda x: (x["db_id"], x["query"])):
                result = judge.score(row["db_id"], row["query"], row["query"])
                if not result["correct"]:
                    invalid.append((row["qid"], row["db_id"], result["error"]))
            print(split, len(rows) - len(invalid), "/", len(rows), "valid references.", flush=True)
            if invalid:
                print("Excluded references", invalid[:20])
            if len(invalid) == len(rows):
                raise RuntimeError("All references failed. Check the database directory.")


class Experiment:
    def __init__(self, args, engine, judge):
        self.args, self.engine, self.judge = args, engine, judge
        self.root = args.out
        self.root.mkdir(exist_ok=True, parents=True)
        self.logs = self.root / "generations"
        self.logs.mkdir(exist_ok=True)
        self.sizes, self.aggregates, self.failure = {}, [], Counter()
        self.packages, self.runs, self.timing = [], [], []
        self.config = json.loads(json.dumps(vars(args), default=str))
        cfg = self.root / "settings.json"
        if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8")) != self.config:
            raise ValueError("These settings differ from the earlier run. Choose a new --out directory.")
        write_json(cfg, self.config)

    def measure(self, rows):
        for r in rows:
            if r["qid"] not in self.sizes:
                self.sizes[r["qid"]] = self.engine.lengths(r)

    def sample(self, rows, state, seed, stream, draws):
        """Store each batch independently, then aggregate both old and new outputs."""
        self.measure(rows)
        items = sorted(rows, key=lambda r: (self.sizes[r["qid"]][0], r["qid"]))
        name = f"{state}-{seed}-{stream}"
        folder = self.logs / name
        folder.mkdir(exist_ok=True)
        counts = defaultdict(Counter)
        n, gen_s, judge_s, tokens = 0, 0., 0., 0
        print("Scoring", name, len(items), "x", draws, flush=True)
        for pos in range(0, len(items), self.args.batch):
            chunk = items[pos:pos+self.args.batch]
            target = folder / f"{pos:06d}.jsonl.gz"
            if not target.exists():
                records = []
                for draw in range(draws):
                    rng = (((seed*10+STATES.index(state))*10+STREAMS.index(stream))*1000+draw)*1000000+pos
                    start = time.perf_counter()
                    result = self.engine.generate(chunk, rng)
                    elapsed = time.perf_counter()-start
                    for row, out in zip(chunk, result, strict=True):
                        records.append((row, dict(model=self.args.model, state=state, seed=seed,
                                        stream=stream, qid=row["qid"], db_id=row["db_id"], draw=draw,
                                        rng=rng, batch_start=pos, generation_s=elapsed/len(chunk), **out)))
                records.sort(key=lambda pair: pair[0]["qid"])
                tmp = target.with_suffix(".part")
                with gzip.open(tmp, "wt", encoding="utf-8") as f:
                    for row, rec in records:
                        start = time.perf_counter()
                        rec.update(self.judge.score(row["db_id"], row["query"], rec["text"]))
                        rec["judge_s"] = time.perf_counter()-start
                        print(json.dumps(rec, ensure_ascii=False), file=f)
                tmp.replace(target)
            with gzip.open(target, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    c = counts[rec["qid"]]
                    c["successes"] += int(bool(rec["correct"]))
                    c["draws"] += 1
                    c["invalid_gold"] |= int(rec["correct"] is None)
                    c["both_empty"] += int(rec["both_empty"])
                    if rec["error"]:
                        self.failure[(name, rec["error"])] += 1
                    n += 1
                    gen_s += rec["generation_s"]
                    judge_s += rec["judge_s"]
                    tokens += rec["output_tokens"]
            if pos % (self.args.batch*20) == 0:
                print(" ", n, "/", len(items)*draws, "draws", flush=True)
        scores = {}
        for r in items:
            c = counts[r["qid"]]
            if c["draws"] != draws:
                raise ValueError(f"Unexpected number of draws for {r['qid']} in {folder}")
            if not c["invalid_gold"]:
                scores[r["qid"]] = c["successes"]/draws
            if stream != "pick":
                self.aggregates.append(dict(model=self.args.model, state=state, seed=seed,
                                       stream=stream, qid=r["qid"], db_id=r["db_id"], **c))
        self.timing.append(dict(run=name, draws=n, output_tokens=tokens, generation_s=gen_s,
                                judge_s=judge_s, tokens_per_s=tokens/max(gen_s, 1e-9)))
        write_csv(self.root / "throughput.csv", self.timing)
        return scores

    def train(self, rows, state, seed, public=None):
        out = self.root / "adapters" / f"{state}-{seed}"
        out.mkdir(exist_ok=True, parents=True)
        summary = out / "training.json"
        if not summary.exists():
            self.engine.load(public=public)
            print("Training", state, seed, len(rows), "examples", flush=True)
            result = self.engine.train(rows, out, seed, self.args.public_epochs if state[0]=="G" else 1)
            write_json(summary, result)
        result = json.loads(summary.read_text(encoding="utf-8"))
        result.pop("history", None)
        self.runs.append(dict(state=state, parent=public.name if public else "G0",
                              adapter=str(out.relative_to(self.root)), **result))
        write_csv(self.root / "runs.csv", self.runs)
        return out

    def run(self):
        a = self.args
        pilot, cross = a.mode == "pilot", a.mode == "cross"
        dev = sample_dev(read(a.data, "V"))
        test = dev if pilot else read(a.data, "T")
        private = random.Random(1102).sample(read(a.data, "S"), 256 if pilot else 768)
        seeds = [17] if pilot else [17, 29, 43]
        candidates, base_scores = [], {}
        if not cross:
            candidates = read(a.data, "P")
            if pilot:
                candidates = random.Random(1101).sample(candidates, 1024)
        self.measure(candidates + dev + test + private)
        longest = max(map(sum, self.sizes.values()))
        print("Maximum prompt + answer tokens", longest, flush=True)
        if longest > a.max_length:
            raise ValueError(f"Use --max-length {longest} or greater and a fresh output path.")

        def evaluate(state, seed):
            self.sample(test, state, seed, "score", 4 if pilot else 8)
            if not pilot and not cross:
                self.sample(dev, state, seed, "dev", 4)

        self.engine.load()
        if not cross:
            base_scores = self.sample(candidates, "G0", 0, "pick", 4 if pilot else 8)
            write_csv(self.root / "selection.csv",
                      (dict(qid=r["qid"], db_id=r["db_id"], p=base_scores.get(r["qid"]))
                       for r in candidates))
            self.sample(test, "G0", 0, "group", 4 if pilot else 16)
        evaluate("G0", 0)
        for seed in seeds:
            arms = {} if cross else treatments(candidates, base_scores, self.sizes,
                                                128 if pilot else 384, seed, uniform=not pilot)
            s_rows = private.copy()
            random.Random(seed).shuffle(s_rows)
            for arm, group in {"S": s_rows, **arms}.items():
                for idx, r in enumerate(group):
                    p, q = self.sizes[r["qid"]]
                    self.packages.append(dict(seed=seed, arm=arm, position=idx, qid=r["qid"],
                                         db_id=r["db_id"], baseline=base_scores.get(r["qid"]),
                                         prompt_tokens=p, answer_tokens=q, pair=r.get("pair"),
                                         match=r.get("match")))
            write_csv(self.root/"packages.csv", self.packages)
            for arm in ["0", *arms]:
                public = None
                if arm != "0":
                    public = self.train(arms[arm], "G"+arm, seed)
                    self.engine.load(public=public)
                    evaluate("G"+arm, seed)
                adapter = self.train(s_rows, "A"+arm, seed, public)
                self.engine.load(public=public, private=adapter)
                evaluate("A"+arm, seed)
        write_csv(self.root / "evaluation.csv", self.aggregates)
        with (self.root / "failures.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "error", "count"])
            for (name, err), n in sorted(self.failure.items()):
                w.writerow([name, err, n])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["check", "pilot", "full", "cross"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--public-epochs", type=int, default=1)
    ap.add_argument("--all-splits", action="store_true", help="In check mode, inspect every reference SQL")
    args = ap.parse_args()
    if args.mode == "check":
        check_sql(args)
        return
    if not args.out:
        ap.error("Provide --out for this model and mode")
    engine = Engine(args.model, micro=args.micro, batch=args.batch, max_length=args.max_length)
    with Judge(args.data / "database") as judge:
        experiment = Experiment(args, engine, judge)
        import torch
        versions = {lib: importlib.metadata.version(lib)
                    for lib in ("torch", "peft", "transformers", "accelerate", "pandas", "numpy")}
        write_json(args.out / "runtime.json", dict(
            versions=versions, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
            gpu_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
            precision="bf16", effective_batch=32, temperature=0.7, top_p=0.95,
            top_k=0, max_new_tokens=256, sampling=True, num_beams=1,
        ))
        experiment.run()
    from report import report
    report(args.out)


if __name__ == "__main__":
    main()
