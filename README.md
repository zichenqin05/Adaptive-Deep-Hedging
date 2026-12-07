# Adaptive Deep Hedging

Zichen Qin's study of when to ask a frozen hedging network for a target position and when to execute its proposal. The paper compares four policies that hedge one short European call with stock. All use the same holdings weights, executable simulated prices and 0.1% proportional trading fee.

| Policy | Consultations after shared entry | Execution |
| --- | --- | --- |
| A | Open and midday | Automatic |
| B | Eligible closes | Automatic |
| C | Open, midday and routed alerts | Gate 2 approves or declines |
| D | Eligible closes and routed alerts | Gate 2 approves or declines |

In the standard simulation, D reduces cumulative ES95 relative to B by 8.437 normalized loss units per 17-contract history, with a paired 95% interval of [−10.957, −5.858]. D minus C is −0.215 [−1.360, +0.854]. D and B differ in both intraday opportunities and close approval. D and C differ in both the timing and frequency of scheduled consultations. See the [scorecard](result/four_policy_event_free/scorecard.csv) and [paired comparisons](result/four_policy_event_free/comparisons.csv).

## Check the paper's results

Use Python 3.12. The archived-results check uses NumPy and pandas. The optional figure also uses Matplotlib. From the repository root, run the following commands.

```sh
python -m pip install numpy==2.3.5 pandas==3.0.1 matplotlib==3.11.2
python -B src/audit_results.py --figure paired-es95.pdf
```

[Research notebook](Adaptive_Hedging_Research.ipynb) recomputes the estimates, shows the actual filled positions at the selected gap, and displays the original plots. Run it from the repository root with the dependencies above and a Jupyter Python kernel. ES95 uses 256 complete histories of 510 sessions each, market seed 15101, and 5,000 paired draws at seed 15102. Fees, fills and model calls are means over the 4,352 contracts per policy. Model-call counts measure target evaluations.

The [standard archive](result/four_policy_event_free) includes contract and history ledgers, raw paired draws, the selected path trace, simulation metadata, and pre-refactor replay fixtures. [Jump and reversal stress](result/final_daily_close) compares C against B over complete histories. [Gradual-move stress](graph/overleaf_80s/adaptive_stress_paired_days.csv) compares C and D over qualifying individual simulated days. The results use different paths and endpoints.

## Reproduce the replay

The base holdings policy is the team's [Deep-Hedging-Implementation](https://github.com/AlpayNatanael/Deep-Hedging-Implementation), revision `c01d7b226197eea9bd769a9f1c53f1f739ae65d0`. Clone it under the default dependency path. The checkpoint is the `ours_CVaR_0` run in its `results/single_call_option/ours_stock/experiment.pt`. The adaptive gates are stored together in `decision_round1_copy.pt` here. The replay checks both file digests before loading them.

```sh
git clone https://github.com/AlpayNatanael/Deep-Hedging-Implementation.git .dependencies/Deep-Hedging-Implementation
git -C .dependencies/Deep-Hedging-Implementation checkout --detach c01d7b226197eea9bd769a9f1c53f1f739ae65d0
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -u src/four_policy_event_free.py check
python -B -u src/four_policy_event_free.py regression
python -B -u src/four_policy_event_free.py run
python -B -u src/four_policy_event_free.py report
```

The four commands above share the default `run-output/four_policy_event_free/` directory. For a second run, pass the same fresh `--output` directory to all four stages. Use `--graph` and `--log` with `report` to redirect figures and its summary. `check` exercises the D timing fixture and replays A, B and C against archived fixtures. `regression` uses the earlier event-free seed 14101 and must reproduce B ES95 68.059668 and C ES95 63.510162 with historical ledger parity. `run` produces the standard experiment's 17 issue ledgers. `report` reconciles them, calculates the comparisons and creates the figures. You can also pass `--dh-root` and `--checkpoint` to use an existing upstream checkout and its exact frozen checkpoint.

| Frozen input | SHA-256 |
| --- | --- |
| Team holdings checkpoint | `65facb8c039f156e31b4fbedce7b8f40447a35af713b4ecfa79f0795b580a3a4` |
| Original two-head gate checkpoint | `31b60ebbef1edbfc87321721b443e05b3ae8ddfa984307942a618153b9200f2c` |

The reference manifest records Python 3.12.14, PyTorch 2.7.1+cpu, NumPy 2.3.5 and pandas 3.0.1. A short checkout path can help Windows installations where PyTorch wheel paths exceed the filesystem limit. The archived jump-and-reversal manifest records the digest of `scripts/general_nn.py` at the earlier upstream revision `b78847e971becc34a1ec5640ee2d51288c96e249` with Windows line endings. Both upstream revisions contain the same holdings checkpoint bytes. The replay models same-quote fills and observable variance. It excludes the premium, spread, slippage and terminal stock liquidation costs.

## Reproduce the jump/reversal and fixed-budget comparisons

Install the same Python dependencies and frozen checkpoints described above. From the repository root, run:

```sh
PYTHONPATH=src python -B -u -m experiments.paper_p0 smoke event_free
PYTHONPATH=src python -B -u -m experiments.paper_p0 smoke stress
PYTHONPATH=src python -B -u -m experiments.paper_p0 run event_free
PYTHONPATH=src python -B -u -m experiments.paper_p0 run stress
PYTHONPATH=src python -B -u -m experiments.paper_p1 smoke
PYTHONPATH=src python -B -u -m experiments.paper_p1 run
```

P0 uses market seed 14101, bootstrap seed 14102, and 256 matched 17-contract histories in each market. The stress replay runs Original daily close and Close-anchored adaptive on the generated quotes. It reuses the archived Basic adaptive contract ledgers after verifying the market hashes and checking ledger parity. The synthetic per-issue ledgers and archived aggregate comparisons in `result/` are replay inputs.

P1 requires both P0 verification files. It calibrates the threshold policy on 64 histories at seed 261201 and tests both complete timing and approval rules on 256 fresh 17-contract histories at seed 261202. For each of the 4,352 test contracts per policy, the replay checks 85 actual network requests, consisting of one entry, 29 closing requests, and 55 intraday requests. The paired bootstrap uses seed 261203.

Keep the default output paths so P1 can find P0's verification files. Both experiments save resumable checkpoints and verification files under `result/paper_p0_jump_extension/` and `result/paper_p1_call_budget/`. Use `--dh-root` if the upstream checkpoint checkout is stored elsewhere.
