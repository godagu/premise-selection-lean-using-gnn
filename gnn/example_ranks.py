"""
Ranks of the gold premises for the proof steps of ONE theorem (the thesis's running / worked example), for BM25 and
any number of trained checkpoints. Same filtered per-pair protocol as evaluate.py (other gold premises of the step are
removed from the candidates; ties count half), plus the top-5 premises each method puts first.

    python -m gnn.example_ranks --cache cache/novel_premises_full --benchmark ~/data/leandojo_benchmark_4 \
        --split novel_premises --part val --theorem Nat.Coprime.coprime_dvd_left \
        --checkpoint GNN=runs/full_v4_best_mrr.pt --checkpoint TEXT=runs/full_v8_text_best_mrr.pt

With --csv FILE, instead writes the rank of EVERY pair of the part for every method (one column per method), to find
other examples:  ... --csv val_ranks.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from gnn.evaluate import RetrievalTask, bm25_score_fn, model_score_fn
from gnn.vocab import TokenVocab


def show(label: str, task: RetrievalTask, score_fn, theorem: str, top: int) -> None:
    states = [s for s in task.ranked_states
              if any(task.pairs["thm"][k] == theorem for k in task.by_state[s])]
    print(f"\n===== {label} =====")
    for s in states:
        scores = score_fn(s)
        for k in task.by_state[s]:
            if task.pairs["thm"][k] != theorem:
                continue
            target, file = int(task.pairs["premise_idx"][k]), task.pairs["file"][k]
            mask = task.accessible(file, theorem)
            for other in task.positives[s]:
                mask[other] = False
            mask[target] = True
            candidates = scores[mask]
            greater = int((candidates > scores[target]).sum())
            ties = int((candidates == scores[target]).sum()) - 1
            rank = 1 + greater + ties / 2
            idx = np.flatnonzero(mask)
            best = idx[np.argsort(-scores[idx], kind="stable")[:top]]
            print(f"step {int(task.pairs['step'][k])}  state {s}  gold {task.premises.names[target]}  "
                  f"rank {rank:g} of {int(mask.sum())} candidates  "
                  f"(seen in training: {target in task.seen})")
            for i, p in enumerate(best, 1):
                print(f"    {i}. {task.premises.names[p]}  {scores[p]:.4f}")


def pair_order(task: RetrievalTask) -> list[int]:
    """Pair indices in the order task.rank() returns their ranks."""
    return [k for s in task.ranked_states for k in task.by_state[s]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--split", required=True, choices=["novel_premises", "random"])
    ap.add_argument("--part", default="val")
    ap.add_argument("--theorem", default="Nat.Coprime.coprime_dvd_left")
    ap.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=PATH",
                    help="repeatable, e.g. GNN=runs/full_v4_best_mrr.pt")
    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--csv", type=Path, help="write the ranks of all pairs of the part to this file instead")
    args = ap.parse_args()
    columns: dict[str, np.ndarray] = {}
    base = None

    def record(label, task, score_fn):
        nonlocal base
        if base is None:
            base = task
        ranks, counts, _ = task.rank(score_fn, verbose=False)
        assert pair_order(task) == pair_order(base), "pair order differs between methods"
        columns[label] = ranks
        columns["candidates"] = counts

    if not args.no_bm25:
        task = RetrievalTask(args.cache, args.benchmark, args.split, args.part)
        vocab = TokenVocab.load(args.cache / "vocab.json")
        for tokens in ("sym", "all"):
            fn = bm25_score_fn(task, vocab, tokens)
            if args.csv:
                record(f"BM25_{tokens}", task, fn)
            else:
                show(f"BM25 ({tokens} tokens)", task, fn, args.theorem, args.top)

    if args.checkpoint:
        import torch
        from gnn.twin_tower import TwinTower, config_from_checkpoint, encoder_kind
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                              else "cpu" if args.device == "auto" else args.device)
        for spec in args.checkpoint:
            label, path = spec.split("=", 1)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            config = config_from_checkpoint(checkpoint)
            text_config = config if encoder_kind(config) == "text" else None
            task = RetrievalTask(args.cache, args.benchmark, args.split, args.part, text_config=text_config)
            model = TwinTower(config).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            started = time.time()
            score_fn = model_score_fn(model, task, device, verbose=False)
            print(f"\n[{label}: {path}, {encoder_kind(config)} encoder, epoch {checkpoint.get('epoch')}, "
                  f"encoded in {time.time() - started:.1f}s]")
            if args.csv:
                record(label, task, score_fn)
            else:
                show(label, task, score_fn, args.theorem, args.top)

    if args.csv:
        order = pair_order(base)
        methods = [m for m in columns if m != "candidates"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair", "state", "step", "theorem", "file", "gold", "seen", "candidates"] + methods)
            for i, k in enumerate(order):
                target = int(base.pairs["premise_idx"][k])
                w.writerow([k, int(base.pairs["state_idx"][k]), int(base.pairs["step"][k]), base.pairs["thm"][k],
                            base.pairs["file"][k], base.premises.names[target], int(target in base.seen),
                            int(columns["candidates"][i])] + [f"{columns[m][i]:g}" for m in methods])
        print(f"wrote {len(order)} pairs x {len(methods)} methods to {args.csv}")


if __name__ == "__main__":
    main()
