"""Question-paired EX, database bootstrap and cross-generation comparisons.

python report.py RUN_DIR [--bootstrap 2000]
python report.py EARLY MAIN LATE --cross OUT_DIR [--bootstrap 2000]

Reads evaluation.csv. M and Q are percentages. D, delta_M, delta_D and
cross-generation differences are percentage points. Each score is an
unbiased draw fraction for a question, never pass@k. See findings.md for
the interpretation of intervals and training-seed sensitivity.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_run(folder):
    path = Path(folder) / "evaluation.csv"
    # Avoid converting e.g. database names "NA" or zero-padded IDs.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    keys = ["model", "state", "stream", "qid", "db_id"]
    numbers = ["seed", "successes", "draws", "invalid_gold", "both_empty"]
    missing = set(keys + numbers) - set(df)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df[df.stream.isin(["score", "group"])].copy()
    if df.model.nunique() != 1 or (df[keys] == "").any().any():
        raise ValueError(f"{path}: expected one model and nonempty identifiers")
    for key in numbers:
        df[key] = df[key].astype("int64")
    if (not df.invalid_gold.isin([0, 1]).all() or (df.draws < 0).any()
            or ((df.draws == 0) & (df.invalid_gold == 0)).any()
            or not df.successes.between(0, df.draws).all()
            or not df.both_empty.between(0, df.draws).all()):
        raise ValueError(f"{path}: invalid count or invalid_gold flag")
    if df.duplicated(["stream", "state", "seed", "qid"]).any():
        raise ValueError(f"{path}: duplicate question/state/seed/stream")
    if (df.groupby("qid").db_id.nunique() != 1).any():
        raise ValueError(f"{path}: inconsistent database for the same qid")

    score = df[df.stream == "score"]
    seeds = sorted(score.loc[score.state == "A0", "seed"].unique())
    states = set(score.state)
    possible = [set("G0 A0".split()), set("G0 A0 GE AE GH AH".split()),
                set("G0 A0 GE AE GH AH GU AU".split())]
    if states not in possible or not seeds:
        raise ValueError(f"{path}: incomplete set of states {sorted(states)}")
    expected = {("score", "G0", 0)}
    expected.update(("score", state, seed) for state in states - {"G0"} for seed in seeds)
    if len(states) > 2 or (df.stream == "group").any():
        expected.add(("group", "G0", 0))
    groups = df.groupby(["stream", "state", "seed"]).size()
    if set(groups.index) != expected or (groups != df.qid.nunique()).any():
        raise ValueError(f"{path}: missing or unmatched question, state, seed or grouping stream")
    valid = df[~df.qid.isin(df.loc[df.invalid_gold == 1, "qid"])]
    if (valid.groupby("stream").draws.nunique() > 1).any():
        raise ValueError(f"{path}: inconsistent draw counts within a stream")
    return df


def paired(runs):
    """Use an identical ordered set of questions and seeds across all runs."""
    def databases(df):
        return df.groupby("qid", sort=True).db_id.first()

    def trained_seeds(df):
        return sorted(df.loc[df.state == "A0", "seed"].unique())

    dbs, seeds = databases(runs[0]), trained_seeds(runs[0])
    excluded = set()
    for df in runs:
        if not dbs.equals(databases(df)) or seeds != trained_seeds(df):
            raise ValueError("Cross-generation question IDs, databases or seeds differ")
        excluded.update(df.loc[df.invalid_gold == 1, "qid"])
    dbs = dbs.drop(index=list(excluded))
    if dbs.empty:
        raise ValueError("No questions with valid reference SQL")
    sizes = {int(df.loc[(df.stream == "score") & df.qid.isin(dbs.index), "draws"].iloc[0])
             for df in runs}
    if len(sizes) != 1:
        raise ValueError("Score draw counts differ between generations")
    return dbs, seeds, sorted(excluded)


def scores(df, ids, seeds, field="successes"):
    """Each matrix has one row per seed and one column per valid question."""
    values = {}
    main = df[df.stream == "score"]
    for state, rows in main.groupby("state"):
        order = [0] if state == "G0" else seeds
        wide = rows.assign(rate=100 * rows[field] / rows.draws).pivot(
            index="seed", columns="qid", values="rate")
        values[state] = wide.loc[order, ids].to_numpy()
    return values


class PairedBootstrap:
    """Apply the same cluster draws to every model, seed and subgroup."""

    def __init__(self, dbs, seeds, reps):
        self.seeds = seeds
        self.codes, self.dbs = pd.factorize(dbs, sort=True)
        n = len(self.dbs)
        eye = np.eye(n)
        boot = np.random.default_rng(20261217).multinomial(n, np.full(n, 1/n), size=reps)
        # Full sample, each database alone, leave-one-database-out, bootstrap.
        self.weights = np.vstack([np.ones(n), eye, 1 - eye, boot])
        self.first_rep = 1 + 2*n

    def estimate(self, values, mask):
        """Columns: equal-DB estimate, question-weighted estimates and replicates."""
        k = len(self.dbs)
        db = self.codes[mask]
        count = np.bincount(db, minlength=k)
        sums = np.stack([np.bincount(db, weights=v[mask], minlength=k) for v in values])
        denom = self.weights @ count
        with np.errstate(invalid="ignore", divide="ignore"):
            weighted = (self.weights @ sums.T).T / denom
        keep = count > 0
        equal = (sums[:, keep] / count[keep]).mean(axis=1) if keep.any() else np.full(len(sums), np.nan)
        return np.column_stack([equal, weighted])

    def summarize(self, estimates, mask, extra=None, detail=None):
        rows = []
        num_db = len(np.unique(self.codes[mask]))
        for metric, matrix in estimates.items():
            # The no-training G0 estimates have one row. Never resample them by seed.
            labels = self.seeds if len(matrix) == len(self.seeds) else [0]
            if metric in ("M_0", "both_empty_G0"):
                labels = [0]
            means = matrix.mean(axis=0)
            for label, values in [*zip(labels, matrix), ("mean", means)]:
                value, equal_db = values[1], values[0]
                samples = values[1 + self.first_rep:]
                samples = samples[np.isfinite(samples)]
                limits = [np.nan] * 4
                if len(samples) and num_db > 1:
                    limits = np.percentile(samples, [2.5, 97.5, 5, 95])
                unit = "%" if metric.startswith(("M_", "Q_", "both_empty_")) else "pp"
                meta = dict(**(extra or {}), metric=metric, seed=label, unit=unit)
                row = dict(**meta, questions=int(mask.sum()), databases=num_db,
                           estimate=value, ci95_lo=limits[0], ci95_hi=limits[1],
                           ci90_lo=limits[2], ci90_hi=limits[3],
                           bootstrap_kept=len(samples), equal_db=equal_db)
                if label == "mean":
                    row.update(seed_min=matrix[:, 1].min(), seed_max=matrix[:, 1].max(),
                               seed_range=np.ptp(matrix[:, 1]))
                rows.append(row)
                if detail is not None:
                    for i, name in enumerate(self.dbs):
                        detail.append(dict(**meta, db_id=name,
                                           questions=int(((self.codes == i) & mask).sum()),
                                           db_only=values[i+2], omit_db=values[i+2+len(self.dbs)]))
        return rows


def metrics(a):
    """Compute paired, signed contrasts after averaging over the same questions."""
    out = {}
    for j in ("0", "E", "H", "U"):
        if "G" + j not in a:
            continue
        m, q = a["G"+j], a["A"+j]
        out["M_"+j], out["Q_"+j], out["D_"+j] = m, q, q-m
        if j != "0":
            out["delta_M_"+j] = m - a["G0"]
            out["delta_D_"+j] = q - m - out["D_0"]
    if "GH" in a:
        for key in ("delta_M_", "delta_D_"):
            out[key+"H_minus_E"] = out[key+"H"] - out[key+"E"]
    return out


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8f")


def difficulty(df, dbs, bs, values, folder):
    # Integer arithmetic assigns exact bin boundaries to the right-hand bin.
    g = df[df.stream == "group"].set_index("qid").loc[dbs.index]
    bins = np.minimum((5*g.successes // g.draws).to_numpy(), 4)
    labels = ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1]"]
    rows, direction, gain = [], [], {}
    masks = {label: bins == i for i, label in enumerate(labels)}
    masks["middle"] = (bins > 0) & (bins < 4)
    for label, mask in masks.items():
        estimates = metrics({k: bs.estimate(v, mask) for k, v in values.items()})
        gain[label] = estimates["D_0"]
        records = bs.summarize(estimates, mask, {"bin": label})
        rows.extend(records)
        column = {labels[0]: "low", "middle": "middle", labels[4]: "high"}.get(label)
        if column:
            for rec in records:
                if rec["metric"] in ("delta_M_E", "delta_M_H", "delta_M_U"):
                    direction.append(dict(package=rec["metric"][-1], seed=rec["seed"],
                                          band=column, delta_M_pp=rec["estimate"]))
    for side, label in [("low", labels[0]), ("high", labels[4])]:
        both = masks["middle"] | masks[label]
        diff = gain["middle"] - gain[label]
        rows.extend(bs.summarize({"D_0": diff}, both, {"bin": "middle_minus_"+side}))
    save(rows, folder/"by_difficulty.csv")
    if direction:
        table = pd.DataFrame(direction).pivot(index=["package", "seed"],
                                              columns="band", values="delta_M_pp")
        table[["low", "middle", "high"]].to_csv(folder/"direction.csv", float_format="%.8f")


def header(dbs, seeds, excluded, reps):
    return [
        f"Scored {len(dbs)} questions across {dbs.nunique()} databases. "
        f"Training seeds {', '.join(map(str, seeds))}.",
        f"Excluded {len(excluded)} questions with invalid reference SQL from every branch. "
        "IDs are in excluded_questions.csv.",
        f"Intervals are percentiles of {reps} paired database resamples. They condition on "
        "the trained models and do not capture all training variability. Compare individual "
        "seeds, equal database weights and leave-one-database-out estimates.",
        "Seed 0 denotes the shared G0 evaluation. Mean rows average seed-specific estimates. "
        "Rates are percentages and differences are percentage points. Missing estimates or "
        "intervals are blank. Subgroups with fewer than two databases have no interval. "
        "bootstrap_kept counts resamples with a defined statistic.",
    ]


def write_notes(path, notes, rows):
    table = ["| Comparison | Metric | Unit | Mean | 95% interval | 90% interval |",
             "|---|---|---|---:|---|---|"]
    def fmt(x):
        return f"{x:.3f}" if np.isfinite(x) else "NA"
    for r in rows:
        if r["seed"] != "mean":
            continue
        if r["metric"].startswith("both_empty_"):
            continue
        table.append(f"| {r.get('comparison', 'within model')} | {r['metric']} | {r['unit']} "
                     f"| {fmt(r['estimate'])} | [{fmt(r['ci95_lo'])}, {fmt(r['ci95_hi'])}] "
                     f"| [{fmt(r['ci90_lo'])}, {fmt(r['ci90_hi'])}] |")
    path.write_text("\n\n".join(notes) + "\n\n" + "\n".join(table) + "\n", encoding="utf-8")


def report(folder, bootstrap=2000):
    folder = Path(folder)
    df = load_run(folder)
    dbs, seeds, excluded = paired([df])
    pd.DataFrame({"qid": excluded}).to_csv(folder/"excluded_questions.csv", index=False)
    bs = PairedBootstrap(dbs, seeds, bootstrap)
    mask = np.ones(len(dbs), bool)
    values = scores(df, dbs.index, seeds)
    results = metrics({k: bs.estimate(v, mask) for k, v in values.items()})
    fractions = scores(df, dbs.index, seeds, "both_empty")
    results.update({"both_empty_"+k: bs.estimate(v, mask) for k, v in fractions.items()})
    details = []
    rows = bs.summarize(results, mask, detail=details)
    save(rows, folder/"metrics.csv")
    save(details, folder/"by_database.csv")
    notes = ["# Execution scores for " + df.model.iloc[0], *header(dbs, seeds, excluded, bootstrap)]
    if "group" in set(df.stream):
        difficulty(df, dbs, bs, values, folder)
        notes.append("Independent G0 draws assign questions to five bins. Low is [0, .2), "
                     "middle is [.2, .8), high is [.8, 1]. The curve is descriptive. "
                     "direction.csv reports changes in public accuracy in percentage points."
                     if "GH" in values else "The G0 difficulty curve is descriptive.")
    if "GH" in values:
        notes.append("Check both delta_M values are positive and delta_D_E < 0 < delta_D_H. "
                     "A positive H minus E contrast alone does not establish opposite signs. "
                     "Comparable quality improvements require the entire 90% interval for "
                     "delta_M_H_minus_E within ±1 pp and independently comparable resources.")
    write_notes(folder/"findings.md", notes, rows)


def cross(folders, out, bootstrap=2000):
    runs = [load_run(p) for p in folders]
    names = [df.model.iloc[0] for df in runs]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("Supply at least two distinct models, oldest first")
    dbs, seeds, excluded = paired(runs)
    bs = PairedBootstrap(dbs, seeds, bootstrap)
    mask = np.ones(len(dbs), bool)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"qid": excluded}).to_csv(out/"cross_excluded_questions.csv", index=False)
    rows, details = [], []
    for i, df in enumerate(runs):
        x = scores(df, dbs.index, seeds)
        new_m, new_q = (bs.estimate(x[k], mask) for k in ("G0", "A0"))
        if i:
            # Take the maximum of whole-system means within every paired draw.
            stats = {"old_advantage": old_q-new_m, "new_gap": new_q-new_m,
                     "retrain_extra": new_q-np.maximum(old_q, new_m)}
            rows.extend(bs.summarize(stats, mask, {"comparison": names[i-1]+" → "+names[i]},
                                     detail=details))
        old_q = new_q
    save(rows, out/"cross_generation.csv")
    save(details, out/"cross_by_database.csv")
    notes = ["# Adjacent generations", *header(dbs, seeds, excluded, bootstrap),
             "For each seed and resample, retrain_extra compares the new specialist to the "
             "better whole-system score of the old specialist and the new general model. "
             "This comparison does not estimate monetary returns or isolate the effect of "
             "specific changes between releases."]
    write_notes(out/"cross_findings.md", notes, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="directories containing evaluation.csv")
    parser.add_argument("--bootstrap", type=int, default=2000, help="paired resamples (default 2000)")
    parser.add_argument("--cross", type=Path, help="output directory for ordered model comparisons")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    if args.cross is not None:
        cross(args.runs, args.cross, args.bootstrap)
    elif len(args.runs) == 1:
        report(args.runs[0], args.bootstrap)
    else:
        parser.error("use --cross OUT_DIR with multiple model directories")
