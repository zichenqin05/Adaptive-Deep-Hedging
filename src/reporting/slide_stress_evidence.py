"""Export the paired gradual-stress evidence for the 80-second talk."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import four_policy_event_free as study
from engine import replay
from experiments.diagnostic_market import Market


@torch.inference_mode()
def collect():
    config = study.get_config(SimpleNamespace(dh_root=study.DEFAULT_TEACHER, checkpoint=None, original=None))
    holdings, gates = study.load_frozen(config)
    market = Market(holdings.contract, "heldout")
    pick = market.info.scenario.isin(["gradual_fall", "gradual_rise"]).to_numpy()
    meta = market.info.loc[pick].reset_index(drop=True).copy()
    quotes, previous = [], []
    for _, prior, prices in market.sessions():
        quotes.append(prices[:, pick])
        previous.append(prior[pick])
    quotes, previous = np.stack(quotes), np.stack(previous)
    np.testing.assert_allclose(quotes[:, 0], previous, atol=1e-10, rtol=0)
    days = meta.event_day.to_numpy()
    paths = np.arange(len(meta))
    stress = quotes[days, :, paths]
    pct = 100 * (stress / stress[:, :1] - 1)
    qualifying = np.where(meta.scenario == "gradual_rise", pct[:, -1] > 10, pct[:, -1] < -10)
    variance = np.tile(market.variance[pick], (len(quotes), 1))
    entry = holdings.propose(0, previous[0], variance[0], np.zeros(len(meta)))
    opening_books = []

    class RecordOpening(replay.PaperAccount):
        observations = 0

        def value(self, spot, mark):
            value = super().value(spot, mark)
            # Through the final selected stress day every session has 391 quotes.
            if self.observations % 391 == 0 and self.observations // 391 < len(quotes):
                day = self.observations // 391
                np.testing.assert_array_equal(spot[:len(meta)], quotes[day, 0])
                opening_books.append(value.copy().reshape(2, len(meta)))
            self.observations += 1
            return value

    with patch.object(replay, "PaperAccount", RecordOpening):
        replay.run_issue(quotes, previous, variance, holdings, gates, config["review_cut"],
                         designs=(study.existing_adaptive.POLICY, study.close_anchored.POLICY),
                         measure_timing=True, initial_target=entry, breakdown=True)
    # In this generator, the next pretrade open is identical to the prior
    # posttrade close: same spot, time to expiry and (path-constant) variance.
    np.testing.assert_array_equal(quotes[days + 1, 0, paths], stress[:, -1])
    np.testing.assert_array_equal(variance[days + 1, paths], variance[days, paths])
    books = np.stack(opening_books, axis=1)
    losses = books[:, days, paths] - books[:, days + 1, paths]
    meta["return_pct"] = pct[:, -1]
    meta["existing_loss"], meta["close_anchored_loss"] = losses
    meta["difference"] = losses[1] - losses[0]
    meta = meta.loc[qualifying].copy()
    return meta, pct[qualifying]


def render(meta, pct, output):
    ink, grid = "#203954", "#dce3e8"
    colors = {"gradual_rise": "#187c83", "gradual_fall": "#ae593a"}
    fig, (price, diffs) = plt.subplots(1, 2, figsize=(12, 3.85), width_ratios=[1, 1.18])
    fig.subplots_adjust(left=.066, right=.972, top=.85, bottom=.24, wspace=.24)
    for ax in (price, diffs):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a6b4c0")
        ax.tick_params(length=0, labelsize=11, colors=ink)
        ax.set_axisbelow(True)
    price.grid(axis="y", color=grid)
    price.axhline(0, color="#788995", lw=1)
    diffs.axvline(0, color="#526675", lw=1.3, ls="--", zorder=1)
    for scenario, y, desc in [("gradual_rise", 1, "Rising days"), ("gradual_fall", 0, "Falling days")]:
        subset = meta.scenario.eq(scenario).to_numpy()
        paths = pct[subset]
        price.plot(paths.T, color=colors[scenario], alpha=.34, lw=.65, rasterized=False)
        delta = meta.loc[subset, "difference"].to_numpy()
        # Stack within narrow x bins, with every dot at its exact measured x.
        bins = np.rint(delta / .12).astype(int)
        for b in np.unique(bins):
            xs = np.sort(delta[bins == b])
            offsets = np.arange(len(xs)) - (len(xs)-1)/2
            offsets *= min(.043, .48/max(len(xs)-1, 1))
            diffs.scatter(xs, y+offsets, c=colors[scenario], s=24, alpha=.72,
                          edgecolors="white", linewidths=.38, zorder=3)
        diffs.scatter(delta.mean(), y-.37, marker="D", s=44, color=ink, zorder=5)
        diffs.annotate(f"mean {delta.mean():+.3f}", (delta.mean(), y-.37),
                       xytext=(10,0), textcoords="offset points", va="center",
                       fontsize=10.5, color=ink, weight="bold")
        print(desc,len(delta),"mean",delta.mean(),"close lower, ties, existing lower",
              int((delta < -1e-9).sum()),int((abs(delta)<=1e-9).sum()),int((delta > 1e-9).sum()),
              "range",delta.min(), delta.max())
    price.set_title("How prices moved", loc="left", color=ink, weight="bold", fontsize=16, pad=12)
    price.set(xlim=(0,390), xticks=[0,130,260,390], xlabel="Minutes after the open", ylabel="Return from open (%)")
    diffs.set_title("Who lost less on the same day?", loc="left", color=ink, weight="bold", fontsize=16, pad=12)
    diffs.set(ylim=(-.58,1.44), yticks=[0,1], yticklabels=["Falls\n(n=53)","Rises\n(n=52)"],
              xlabel="Close-anchored loss minus Existing loss")
    lo, hi = meta.difference.min(), meta.difference.max()
    diffs.set_xlim(lo-.10*(hi-lo),hi+.08*(hi-lo))
    for ax in (price,diffs):
        ax.xaxis.label.set_size(11)
        ax.xaxis.label.set_color(ink)
    fig.text(.06,.025,"One line per simulated session",fontsize=10.5,color=ink)
    fig.text(.54,.025,"Each dot = one paired day     ◆ = group mean",fontsize=10.5,color=ink)
    for ext in ["png","pdf"]:
        fig.savefig(output / f"adaptive_stress_evidence.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=study.ROOT / 'run-output/gradual-stress')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, price_paths = collect()
    for group, n, expected in [("gradual_rise",52,[7.3357,7.3291]),("gradual_fall",53,[2.2980,2.5631])]:
        part = data[data.scenario.eq(group)]
        assert len(part) == n
        np.testing.assert_allclose(part[["existing_loss","close_anchored_loss"]].mean(),expected,atol=.00005,rtol=0)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    data[["scenario","seed","path","event_day","return_pct","existing_loss","close_anchored_loss","difference"]].to_csv(
        folder / "adaptive_stress_paired_days.csv",index=False)
    render(data, price_paths, folder)
