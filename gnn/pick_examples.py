"""
Pick candidate worked examples from the per-pair rank table written by `example_ranks --csv` (run where the CSV is).

    python -m gnn.pick_examples --csv val_ranks.csv --benchmark ~/data/leandojo_benchmark_4 --split novel_premises

Prints: how often the GNN beats the text encoder, then short single-premise steps in three groups
(GNN clearly better, text clearly better, typical = log rank ratio near the median), with the state and tactic.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def step_texts(benchmark: Path, split: str, part: str) -> dict[int, tuple[str, str]]:
    """step id -> (state_before, tactic), numbered exactly like evaluate.reconstruct_pairs."""
    out, step_id = {}, -1
    for thm in json.loads((benchmark / split / f"{part}.json").read_text(encoding="utf-8")):
        for step in thm.get("traced_tactics", []):
            annotated = step.get("annotated_tactic")
            if not annotated or len(annotated) < 2 or not step.get("state_before"):
                continue
            step_id += 1
            out[step_id] = (step["state_before"], step["tactic"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--split", default="novel_premises")
    ap.add_argument("--part", default="val")
    ap.add_argument("--a", default="GNN")
    ap.add_argument("--b", default="TEXT")
    ap.add_argument("--max-chars", type=int, default=160, help="only states at most this long (readable in a figure)")
    ap.add_argument("--n", type=int, default=6, help="examples per group")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    a, b = args.a, args.b
    ratio = [math.log(float(r[b]) / float(r[a])) for r in rows]          # > 0: A (GNN) ranks the gold premise better
    wins = sum(x > 0 for x in ratio)
    ties = sum(x == 0 for x in ratio)
    med = sorted(ratio)[len(ratio) // 2]
    print(f"{len(rows)} pairs: {a} better in {wins} ({100 * wins / len(rows):.1f}%), {b} better in "
          f"{len(rows) - wins - ties}, ties {ties}; median rank ratio {b}/{a} = {math.exp(med):.2f}")
    for seen in ("1", "0"):
        sub = [x for x, r in zip(ratio, rows) if r["seen"] == seen]
        print(f"  {'seen' if seen == '1' else 'unseen'}: {a} better in {100 * sum(x > 0 for x in sub) / len(sub):.1f}% "
              f"of {len(sub)} pairs")

    texts = step_texts(args.benchmark, args.split, args.part)
    gold_per_step: dict[str, int] = {}
    for r in rows:
        gold_per_step[r["step"]] = gold_per_step.get(r["step"], 0) + 1
    pool = [(x, r) for x, r in zip(ratio, rows)
            if gold_per_step[r["step"]] == 1 and len(texts[int(r["step"])][0]) <= args.max_chars]
    print(f"{len(pool)} single-premise steps with a state of at most {args.max_chars} characters")

    methods = [k for k in rows[0] if k not in ("pair", "state", "step", "theorem", "file", "gold", "seen", "candidates")]

    def show(title, items):
        print(f"\n===== {title} =====")
        for x, r in items[: args.n]:
            state, tactic = texts[int(r["step"])]
            print(f"\n--- {r['theorem']}  (step {r['step']}, {r['file']})")
            print(f"gold: {r['gold']}  ({'seen' if r['seen'] == '1' else 'unseen'}), {r['candidates']} candidates")
            print("ranks: " + ", ".join(f"{m} {r[m]}" for m in methods))
            print(f"tactic: {tactic}")
            print(state)

    show(f"{a} clearly better (top 10, {b} >= 100)",
         sorted([p for p in pool if float(p[1][a]) <= 10 and float(p[1][b]) >= 100], key=lambda p: -p[0]))
    show(f"{b} clearly better (top 10, {a} >= 100)",
         sorted([p for p in pool if float(p[1][b]) <= 10 and float(p[1][a]) >= 100], key=lambda p: p[0]))
    show("typical (rank ratio near the median, both in the top 200)",
         sorted([p for p in pool if float(p[1][a]) <= 200 and float(p[1][b]) <= 200], key=lambda p: abs(p[0] - med)))


if __name__ == "__main__":
    main()
