"""Frozen daily teacher, causal alarms, and two trainable routing decisions."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from market import Contract, MINUTES, expected_shortfall, mark_and_delta


class Teacher:
    def __init__(self, teacher_root, checkpoint):
        sys.path.insert(0, str(Path(teacher_root).resolve()))
        from scripts.general_nn import _TradingPolicy
        from scripts.settings import Settings

        data = torch.load(checkpoint, weights_only=True, map_location="cpu")
        settings = Settings.from_dict(data["settings"])
        if len(settings.stocks) != 1 or len(settings.instruments) != 1:
            raise ValueError("Use the stock-only, single-call checkpoint")
        stock, inst = settings.stocks[0], settings.instruments[0]
        if (stock.call_quantity, inst.kind, inst.multiplier, inst.tradable) != (1, "stock", 1, True):
            raise ValueError("Pilot assumes one call and one tradable unmultipled stock")
        self.run_id = next(r["run_id"] for r in data["runs"] if r["objective"] == "CVaR")
        self.model = _TradingPolicy(settings, data["method"])
        self.model.load_state_dict(data["models"][self.run_id], strict=True)
        self.model.eval().requires_grad_(False)
        self.contract = Contract(stock.initial_price, stock.strike, stock.initial_variance,
                                 settings.number_of_days, settings.time_step,
                                 settings.cost_rate if inst.cost_rate is None else inst.cost_rate)

    @torch.inference_mode()
    def propose(self, day, spot, variance, position):
        c = self.contract
        scaled_price = np.log(spot / c.strike) / np.sqrt(c.variance * c.days * c.year_per_day)
        inputs = np.column_stack((scaled_price, np.broadcast_to(variance, spot.shape) / c.variance - 1,
                                  position))
        return self.model.networks[day](torch.as_tensor(inputs, dtype=torch.float64)).numpy()[:, 0]


class Detector:
    """Signal bits: 1 move, 2 hedged-book loss, 4 inventory mismatch, 8 scheduled."""
    def __init__(self, paths):
        self.last_quote = None
        self.review_value = None
        self.mismatch_band = np.zeros(paths)

    def observe(self, minute, spot, previous_close, book, mismatch):
        if self.review_value is None:
            self.review_value = book.copy()
        reference = previous_close if minute == 0 else self.last_quote
        move = spot / reference - 1.0
        loss = self.review_value - book
        # Signed bands re-arm on recovery and also flag worsening or a reversal.
        band = np.sign(mismatch) * np.floor(np.abs(mismatch) / 0.15)
        changed = (band != self.mismatch_band) & (np.abs(band) >= 1) & (
            (np.sign(band) != np.sign(self.mismatch_band)) |
            (np.abs(band) > np.abs(self.mismatch_band)))
        reason = (np.abs(move) >= 0.0075).astype(int) + 2 * (loss >= 0.35) + 4 * changed
        reason += 8 * (minute in (0, MINUTES // 2))
        self.mismatch_band = band
        self.last_quote = spot.copy()
        return reason, move, loss

    def reviewed(self, selected, book):
        self.review_value[selected] = book[selected]


def features(contract, spot, variance, remaining, position, delta, move, loss):
    cols = np.broadcast_arrays(np.log(spot / contract.strike), np.sqrt(variance),
                               remaining / (contract.days * contract.year_per_day),
                               position, delta - position, move, loss / contract.strike)
    return np.column_stack(cols).astype("float32")


def proposal_inputs(contract, spot, position, proposal):
    quantity = proposal - position
    return np.column_stack((quantity, np.abs(quantity) * spot * contract.fee_rate)).astype("float32")


class DecisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.review = nn.Linear(16, 1)
        self.order = nn.Sequential(nn.Linear(18, 12), nn.Tanh(), nn.Linear(12, 1))
        for key, width in (("state", 7), ("proposal", 2)):
            self.register_buffer(key + "_mean", torch.zeros(width))
            self.register_buffer(key + "_scale", torch.ones(width))

    def encode(self, state):
        return self.encoder((state - self.state_mean) / self.state_scale)

    def order_logits(self, encoded, proposal):
        extra = (proposal - self.proposal_mean) / self.proposal_scale
        return self.order(torch.cat((encoded, extra), dim=1)).flatten()


def training_examples(teacher, n, seed):
    """Counterfactual supervision: ES95 difference over a simulated 60-minute hold.

    The two arms see identical stock returns; this is a local proxy for the
    terminal risk, deliberately stated separately from the final evaluation.
    """
    rng = np.random.default_rng(seed)
    c = teacher.contract
    day = rng.integers(0, c.days, n)
    minute = rng.integers(0, MINUTES, n)
    remaining = (c.days - day - minute / MINUTES) * c.year_per_day
    spot = c.spot * np.exp(rng.normal(0, 0.11, n))
    variance = c.variance * rng.choice([1.0, 4.0], n)
    mark, delta = mark_and_delta(spot, variance, remaining, c.strike)
    position = delta + rng.normal(0, rng.choice([0.03, 0.30], n))
    # Independent nuisance features approximate observed shocks and book changes.
    move = rng.normal(0, 0.012, n)
    drift_loss = rng.normal(0, 0.3, n)
    target = np.empty(n)
    for d in np.unique(day):
        mask = day == d
        target[mask] = teacher.propose(int(d), spot[mask], variance[mask], position[mask])
    horizon = np.minimum(remaining, 60 / MINUTES * c.year_per_day)
    noise = rng.normal(size=(n, 96))
    vt = (variance * horizon)[:, None]
    future = spot[:, None] * np.exp(-0.5 * vt + np.sqrt(vt) * noise)
    future_mark, _ = mark_and_delta(future, variance[:, None], (remaining - horizon)[:, None], c.strike)
    move_s = future - spot[:, None]
    call_loss = future_mark - mark[:, None]
    hold = expected_shortfall(call_loss - position[:, None] * move_s)
    fee = np.abs(target - position) * spot * c.fee_rate
    trade = expected_shortfall(call_loss - target[:, None] * move_s) + fee
    worthwhile = (trade < hold).astype("float32")
    return (torch.from_numpy(features(c, spot, variance, remaining, position, delta, move, drift_loss)),
            torch.from_numpy(proposal_inputs(c, spot, position, target)), torch.from_numpy(worthwhile))


def fit(teacher, count, epochs, seed):
    torch.manual_seed(seed)
    model = DecisionNet()
    state, extra, label = training_examples(teacher, count, seed + 1)
    val, val_extra, val_label = training_examples(teacher, max(256, count // 4), seed + 2)
    if label.unique().numel() != 2 or val_label.unique().numel() != 2:
        raise ValueError("Counterfactual labels need both classes; increase sample size")
    for prefix, x in (("state", state), ("proposal", extra)):
        getattr(model, prefix + "_mean").copy_(x.mean(0))
        getattr(model, prefix + "_scale").copy_(x.std(0).clamp_min(1e-5))
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for rows in torch.randperm(len(label)).split(128):
            enc = model.encode(state[rows])
            loss = bce(model.review(enc).flatten(), label[rows])
            loss += bce(model.order_logits(enc, extra[rows]), label[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        enc = model.encode(val)
        review = model.review(enc).flatten().sigmoid()
        # Retain roughly 95% of profitable validation proposals at the coarse gate.
        threshold = float(torch.quantile(review[val_label.bool()], 0.05))
        order = model.order_logits(enc, val_extra).sigmoid() >= 0.5
        diagnostics = dict(train_positive_rate=float(label.mean()), validation_size=len(val),
                           validation_order_accuracy=float((order == val_label.bool()).float().mean()),
                           review_threshold=threshold, order_threshold=0.5)
    return model, diagnostics
