"""Train the routing heads and replay three virtual accounts on common quotes."""
from engine.paths import PROJECT_ROOT

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy
import torch

from market import (EVENT_DAY, MINUTES, SCENARIOS, PaperAccount, expected_shortfall,
                    mark_and_delta, quotes)
from policy import DecisionNet, Detector, Teacher, features, fit, proposal_inputs


ROOT = PROJECT_ROOT
DEFAULT_TEACHER = ROOT / ".dependencies" / "Deep-Hedging-Implementation"
STRATEGIES = ("scheduled", "every_minute", "adaptive")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


@torch.inference_mode()
def replay(teacher, model: DecisionNet, cutoff, scenario, strategy, paths, seed):
    c = teacher.contract
    account, detector = PaperAccount(paths), Detector(paths)
    calls = np.zeros(paths, dtype=int)
    reviews = np.zeros(paths, dtype=int)
    trace = []
    for day, minute, spot, variance, remaining, prev_close in quotes(c, scenario, paths, seed):
        mark, delta = mark_and_delta(spot, variance, remaining, c.strike)
        book = account.value(spot, mark)
        old = account.position.copy()
        target = old.copy()
        allowed = np.zeros(paths, dtype=bool)
        prob1 = np.full(paths, np.nan)
        prob2 = np.full(paths, np.nan)
        reason = np.zeros(paths, dtype=int)
        called = np.zeros(paths, dtype=bool)
        if minute != MINUTES:
            reason, move, loss = detector.observe(minute, spot, prev_close, book, delta - old)
            eligible = reason != 0
            if strategy == "scheduled":
                eligible = (reason & 8) != 0
            elif strategy == "every_minute":
                eligible = np.ones(paths, dtype=bool)
            idx = np.flatnonzero(eligible)
            reviews += eligible
            detector.reviewed(eligible, book)
            if len(idx):
                state = features(c, spot[idx], variance, remaining, old[idx], delta[idx], move[idx], loss[idx])
                encoded = model.encode(torch.from_numpy(state))
                prob1[idx] = model.review(encoded).flatten().sigmoid().numpy()
                selected = np.ones(len(idx), dtype=bool)
                if strategy == "adaptive":
                    selected = (prob1[idx] >= cutoff) | (np.abs(move[idx]) >= 0.05)
                detailed = idx[selected]
                if len(detailed):
                    called[detailed] = True
                    target[detailed] = teacher.propose(day, spot[detailed], variance, old[detailed])
                    extra = proposal_inputs(c, spot[detailed], old[detailed], target[detailed])
                    logits = model.order_logits(encoded[selected], torch.from_numpy(extra))
                    prob2[detailed] = logits.sigmoid().numpy()
                    allowed[detailed] = prob2[detailed] >= 0.5
        calls += called
        quantity, fee = account.execute(spot, target, allowed, c.fee_rate)
        if strategy == "adaptive" and scenario in ("gap", "reversal") and (
            (day == EVENT_DAY - 1 and minute == MINUTES) or day == EVENT_DAY
        ):
            trace.append(dict(scenario=scenario, strategy=strategy, path_id=0, day=day, minute=minute,
                              spot=spot[0], reason=int(reason[0]), teacher_called=int(called[0]),
                              approved=int(allowed[0]), position_before=old[0], position_after=account.position[0],
                              target=target[0] if called[0] else "", fee=fee[0], filled_qty=quantity[0],
                              gate1=prob1[0] if np.isfinite(prob1[0]) else "",
                              gate2=prob2[0] if np.isfinite(prob2[0]) else "", cash=account.cash[0]))
    payoff = np.maximum(spot - c.strike, 0)
    losses = -account.value(spot, payoff)
    rows = [dict(scenario=scenario, strategy=strategy, path_id=i, loss=losses[i],
                 fees=account.fees[i], trades=account.trades[i], teacher_calls=calls[i],
                 reviews=reviews[i], final_spot=spot[i], terminal_payoff=payoff[i],
                 final_cash=account.cash[i], final_position=account.position[i]) for i in range(paths)]
    summary = dict(scenario=scenario, strategy=strategy, n_paths=paths, cvar95=expected_shortfall(losses),
                   mean_fees=account.fees.mean(), mean_trades=account.trades.mean(),
                   mean_teacher_calls=calls.mean(), mean_reviews=reviews.mean())
    return summary, rows, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "result" / "pilot")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--paths", type=int, default=128, help="test paths per scenario")
    parser.add_argument("--examples", type=int, default=4096, help="training states")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if min(args.paths, args.examples, args.epochs) < 1 or args.seed < 0:
        parser.error("Use positive sizes and a nonnegative seed")
    if args.output.exists():
        parser.error("Output already exists; choose a new --output for a separate run")
    checkpoint = args.checkpoint or (args.teacher_root / "results/single_call_option/ours_stock/experiment.pt")
    torch.set_num_threads(1)
    teacher = Teacher(args.teacher_root, checkpoint)
    model, diagnostics = fit(teacher, args.examples, args.epochs, args.seed)
    scores, paths, trace = [], [], []
    seeds = {s: args.seed + 1000 + i for i, s in enumerate(SCENARIOS)}
    for scenario in SCENARIOS:
        for strategy in STRATEGIES:
            score, detail, sample = replay(teacher, model, diagnostics["review_threshold"],
                                           scenario, strategy, args.paths, seeds[scenario])
            scores.append(score)
            paths.extend(detail)
            trace.extend(sample)
    manifest = dict(seed=args.seed, train_state_seed=args.seed + 1, val_state_seed=args.seed + 2,
                    test_seeds=seeds, training_states=args.examples, epochs=args.epochs,
                    paths_per_scenario=args.paths, diagnostics=diagnostics, contract=vars(teacher.contract),
                    teacher_run=teacher.run_id, teacher_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                  torch=str(torch.__version__)), minutes_per_day=MINUTES, event_day=EVENT_DAY,
                    schedule_minutes=[0, MINUTES // 2], severe_return=0.05, stock_return_threshold=0.0075,
                    book_loss_threshold=0.35, mismatch_band_width=0.15,
                    market="Synthetic zero-rate diffusion, constant variance within scenario; controlled stresses.",
                    label="Paired 60-minute ES95 benefit after fee, 96 shared shocks; end-of-life horizon capped.",
                    execution="Immediate executable synthetic quote; proportional fee; free terminal marking.",
                    teacher_mapping="Frozen daily head; actual filled inventory, original log-price and variance scaling.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        write_csv(folder / "summary.csv", scores)
        write_csv(folder / "path_metrics.csv", paths)
        write_csv(folder / "trace.csv", trace)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        torch.save({"state_dict": model.state_dict(), "diagnostics": diagnostics}, folder / "decision.pt")
        folder.rename(args.output)
    print(f"Saved {len(scores)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
