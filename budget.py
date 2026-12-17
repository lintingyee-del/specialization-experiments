"""Extrapolate measured pilot throughput to the same-size full experiment."""
import argparse
import csv
from pathlib import Path


def estimate(path):
    def rows(file):
        with (path/file).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    trained = rows("runs.csv")
    sampled = rows("throughput.csv")
    total = lambda data, column: sum(float(r[column]) for r in data)
    print("Completion times assume unchanged hardware, lengths, batch sizes and one epoch.")
    draw_time = (total(sampled, "generation_s") + total(sampled, "judge_s")) / total(sampled, "draws")
    rates = {}
    for stage, count in [("G", 128), ("A", 256)]:
        batch = [r for r in trained if r["state"].startswith(stage)]
        if not batch:
            raise ValueError("Provide a completed pilot directory")
        n = sum(1 for r in rows("packages.csv") if r["arm"] == ("E" if stage == "G" else "S"))
        rates[stage] = total(batch, "train_seconds")/total(batch, "epochs")/(n or count)
    print("Draws:", int(total(sampled, "draws")))
    print("Generation tokens/s:", round(total(sampled, "output_tokens") /
                                        total(sampled, "generation_s"), 2))
    print("Training + inference + scoring, measured pilot hours:",
          round((total(trained, "train_seconds") + draw_time*total(sampled, "draws"))/3600, 3))
    hours = (247920 * draw_time + 9 * 384 * rates["G"] + 12 * 768 * rates["A"]) / 3600
    print("Projected full hours, same scale:", round(hours, 2))
    print("Excludes loading, I/O, setup and retries. Remeasure after switching models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    estimate(parser.parse_args().pilot)
