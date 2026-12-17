"""Treatment sampling. No outcome of a trained branch is used here."""
from collections import defaultdict
import random


def sample_dev(rows, n=200):
    rng = random.Random(1103)
    pools = defaultdict(list)
    for row in rows:
        pools[row["db_id"]].append(row)
    for group in pools.values():
        rng.shuffle(group)
    ids = sorted(pools)
    out = []
    while len(out) < min(n, len(rows)):
        for db in ids:
            if pools[db]:
                out.append(pools[db].pop())
            if len(out) == n:
                break
    return out


def treatments(candidates, scores, sizes, count, seed, uniform=True, unit=32):
    """Match disjoint high/low baseline accuracy examples, same DB first.

    Invalid references do not receive a score. U draws from all valid P,
    so it can overlap two treatment arms. No ordering forced for ties.
    """
    rng = random.Random(7500 + seed)
    pools = defaultdict(list)
    for row in candidates:
        if row["qid"] in scores:
            pools[row["db_id"]].append(row)
    score = lambda r: scores[r["qid"]]
    low, high = [], []
    for group in pools.values():
        if len(group) < 2:
            continue
        rng.shuffle(group)
        group.sort(key=score)
        n = max(1, len(group)//3)
        low.extend(group[:n])
        high.extend(group[-n:])
    rng.shuffle(high)
    rng.shuffle(low)

    def distance(a, b):
        p, q = sizes[a["qid"]]
        u, v = sizes[b["qid"]]
        return abs(p-u) + abs(q-v)

    pairs, unused = [], []
    for a in high:
        eligible = [b for b in low if a["db_id"] == b["db_id"] and score(a) > score(b)]
        if not eligible:
            unused.append(a)
            continue
        b = min(eligible, key=lambda x: distance(a, x))
        low.remove(b)
        pairs.append((a, b, "same_db"))
    if len(pairs) < count:
        for a in unused:
            eligible = [b for b in low if score(a) > score(b)
                        and sizes[a["qid"]][0]//128 == sizes[b["qid"]][0]//128]
            if eligible:
                b = min(eligible, key=lambda x: distance(a, x))
                low.remove(b)
                pairs.append((a, b, "length_bin"))
    n = min(len(pairs)//unit*unit, count)
    if n == 0:
        raise ValueError(f"Only {len(pairs)} strictly ordered pairs: inspect picking scores and SQL errors. "
                         "Try a larger candidate sample or another model, without relabeling ties.")
    # Prefer within-DB pairs, then use a random matched subset. Choose
    # among draws using token balance only, never downstream quality.
    same = [p for p in pairs if p[2] == "same_db"]
    extra = [p for p in pairs if p[2] != "same_db"]

    def draw():
        k = min(n, len(same))
        return rng.sample(same, k) + rng.sample(extra, n-k)

    def imbalance(subset):
        x = sum(sum(sizes[a["qid"]]) for a, _, _ in subset)
        y = sum(sum(sizes[b["qid"]]) for _, b, _ in subset)
        return abs(x-y)/(x+y)

    selected = min((draw() for _ in range(50)), key=imbalance)
    arms = {"E": [], "H": []}
    for i, (e, h, reason) in enumerate(selected):
        arms["E"].append(dict(e, pair=i, match=reason))
        arms["H"].append(dict(h, pair=i, match=reason))
    if uniform:
        all_valid = [r for group in pools.values() for r in group]
        arms["U"] = rng.sample(all_valid, n)
    for rows in arms.values():
        rng.shuffle(rows)
    return arms
