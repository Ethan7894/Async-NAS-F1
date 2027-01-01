"""Rebuild summary.csv from the archived GH200 runs using only Python 3."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent


def summarize(runs):
    regular = [r for r in runs if r["probe"] == "False"]
    timed = [r for r in runs if r["probe"] == "True"]
    first = regular[0]
    assert len(regular) in (3, 7)
    assert len(timed) == (0 if first["study"] == "wide" else len(regular))
    assert all(r["generated"] == first["generated"] for r in runs)
    for r in runs:
        assert r["passed"] == r["stable"] == "True"
        assert r["matching_requests"] == r["requests"]
        rate = 1000 * int(r["generated"]) / float(r["cuda_ms"])
        assert abs(rate - float(r["generated_per_s"])) < 0.001

    # Throughput and latency come from separate builds of the same setting.
    keys = ("study", "job", "slots", "controllers", "workers", "chunk_cap",
            "aggregate_budget", "join_window_ns", "generated")
    result = {k: first[k] for k in keys}
    rates = [float(r["generated_per_s"]) for r in regular]
    result.update(trials=len(regular),
                  cuda_ms=median(float(r["cuda_ms"]) for r in regular),
                  tokens_s=median(rates), min_tokens_s=min(rates), max_tokens_s=max(rates))
    for k in ("ttft_ms", "tpot_ms"):
        result[k] = median(float(r[k]) for r in timed) if timed else ""

    # A paired dispatch accounts for two offers. In the many-scheduler
    # experiment each group, including a singleton, contributes one count.
    for k in ("offers", "joined_pairs", "groups"):
        values = [int(r[k]) for r in timed if r[k]]
        result[k] = sum(values) if values else ""
    result["paired_pct"] = ""
    result["mean_group_size"] = ""
    if result["offers"] and result["joined_pairs"] != "":
        result["paired_pct"] = round(200 * result["joined_pairs"] / result["offers"], 3)
    if result["groups"]:
        result["mean_group_size"] = round(result["offers"] / result["groups"], 3)
    result["setting"] = first["setting"]
    return result


def main():
    by_setting = defaultdict(list)
    with (HERE / "trials.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["warmup"] == "False":
                by_setting[row["job"], row["setting"]].append(row)
    rows = [summarize(runs) for runs in by_setting.values()]
    rows.sort(key=lambda r: (r["job"], int(r["slots"]), int(r["controllers"]),
                             int(r["chunk_cap"]), int(r["join_window_ns"] or 0)))
    with (HERE / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(f"Rebuilt {len(rows)} settings from {len(set(r['job'] for r in rows))} jobs.")


if __name__ == "__main__":
    main()
