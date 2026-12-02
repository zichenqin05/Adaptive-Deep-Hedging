"""Continuous stochastic market with an event-free default and explicit archived stress mode."""
import numpy as np

from market import MINUTES

ISSUES = 17
SESSIONS = 30 * ISSUES
HISTORIES = 256
SEED = 12101
DEVELOPMENT_SEED = 12001
LAW = dict(
    annual_arithmetic_drift=0.0,
    annual_variance_calm=0.04, annual_variance_high=0.16,
    daily_probability_calm_to_high=0.035, daily_probability_high_to_calm=0.16,
    initially_high_probability=0.035 / (0.035 + 0.16),
    daily_variance_share_overnight=0.30, daily_variance_share_session=0.70,
    daily_event_probability=0.035, opening_share_of_events=0.35,
    positive_share_of_events=0.50, extreme_share_of_events=0.08,
    ordinary_absolute_simple_return=[0.04, 0.12], extreme_absolute_simple_return=[0.20, 0.30],
    intraday_start_minute_inclusive=[30, 250],
    full_reversal_share_of_events=0.50, reversal_delay_minutes_inclusive=[20, 120],
)
EVENT_FREE_LAW = {**LAW,'daily_event_probability':0.}


class LongMarket:
    def __init__(self, seed, histories, sessions, *, issue_at_close=False, stress=False):
        # Split planning and continuous diffusion into independent random streams.
        plan_seed, quote_seed = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(quote_seed)
        self.close = np.full(histories, 100.)
        self.session = 0
        self.size = histories
        self.issue_at_close = issue_at_close
        law = LAW if stress else EVENT_FREE_LAW
        rng = np.random.default_rng(plan_seed)
        shape = (sessions, histories)
        transitions = rng.random((sessions + int(issue_at_close), histories))
        high = np.empty(transitions.shape, dtype=bool)
        high[0] = transitions[0] < LAW['initially_high_probability']
        for day in range(1, len(high)):
            high[day] = np.where(
                high[day-1], transitions[day] >= LAW['daily_probability_high_to_calm'],
                transitions[day] < LAW['daily_probability_calm_to_high'])
        if issue_at_close:
            self.starting_close_variance = np.where(high[0], LAW['annual_variance_high'], LAW['annual_variance_calm'])
        self.high = high[int(issue_at_close):]
        self.variance = np.where(self.high, LAW['annual_variance_high'], LAW['annual_variance_calm'])
        self.event = rng.random(shape) < law['daily_event_probability']
        self.extreme = self.event & (rng.random(shape) < LAW['extreme_share_of_events'])
        self.opening = rng.random(shape) < LAW['opening_share_of_events']
        sign = np.where(rng.random(shape) < LAW['positive_share_of_events'], 1, -1)
        magnitude = np.where(
            self.extreme, rng.uniform(*LAW['extreme_absolute_simple_return'], shape),
            rng.uniform(*LAW['ordinary_absolute_simple_return'], shape))
        intraday = rng.integers(30, 251, shape)
        self.onset = np.where(self.event, np.where(self.opening, 0, intraday), -1)
        self.return_at_jump = np.where(self.event, magnitude * sign, 0.)
        self.jump = np.log1p(self.return_at_jump)
        self.reversal = self.event & (rng.random(shape) < LAW['full_reversal_share_of_events'])
        self.fork = np.where(self.reversal, self.onset + rng.integers(20, 121, shape), -1)

    def trace_plan(self):
        qualifying = self.extreme & self.reversal & ~self.opening
        qualifying[:30] = False  # illustrate a shock after at least one book has reset
        session, history = map(int, np.argwhere(qualifying)[0])
        return dict(rule='Earliest session after issue 1 with a planned intraday extreme full reversal, then lowest history index',
                    session=session, history=history, issue=session // 30 + 1,
                    day=session % 30, onset=int(self.onset[session, history]),
                    reversal=int(self.fork[session, history]), planned_jump=float(self.return_at_jump[session, history]))

    def issues(self, contract, count):
        for issue in range(1, count + 1):
            start = self.session
            issue_prior_close = self.close.copy()
            underlying = []
            for day in range(start, start + contract.days):
                var = self.variance[day]
                overnight = contract.year_per_day * LAW['daily_variance_share_overnight']
                intraday = contract.year_per_day * LAW['daily_variance_share_session'] / MINUTES
                dt = np.r_[overnight, np.full(MINUTES, intraday)][:, None]
                daily_drift = LAW['annual_arithmetic_drift']
                steps = (daily_drift - .5 * var) * dt + np.sqrt(var * dt) * self.rng.standard_normal((MINUTES + 1, self.size))
                for times, change in ((self.onset[day], self.jump[day]), (self.fork[day], -self.jump[day])):
                    ids = np.flatnonzero(times >= 0)
                    steps[times[ids], ids] += change[ids]
                if day == 0 and not self.issue_at_close:
                    # Session zero opens from the initial anchor; an imposed opening shock still applies.
                    steps[0] = np.where(self.onset[day] == 0, self.jump[day], 0.)
                prices = self.close * np.exp(np.cumsum(steps, axis=0))
                underlying.append(prices)
                self.close = prices[-1].copy()
            self.session += contract.days
            raw = np.stack(underlying)
            anchor = issue_prior_close if self.issue_at_close else raw[0, 0].copy()
            normalized = 100. * (raw / anchor)
            previous = np.vstack((np.full(self.size, 100.), normalized[:-1, -1]))
            yield issue, normalized, previous, self.variance[start:self.session], anchor, raw[-1, -1]

    def observed_conditions(self, issue, normalized, previous):
        start = (issue - 1) * 30
        span = slice(start, start + 30)
        gaps = normalized[:, 0] / previous - 1
        moves = normalized[:, 1:] / normalized[:, :-1] - 1
        return dict(high_sessions=self.high[span].sum(axis=0),
                    imposed_events=self.event[span].sum(axis=0),
                    imposed_extreme=self.extreme[span].sum(axis=0),
                    imposed_opening=(self.event[span] & self.opening[span]).sum(axis=0),
                    imposed_up=(self.return_at_jump[span] > 0).sum(axis=0),
                    imposed_down=(self.return_at_jump[span] < 0).sum(axis=0),
                    imposed_reversals=self.reversal[span].sum(axis=0),
                    max_open_gap=abs(gaps).max(axis=0),
                    max_intraday_move=abs(moves).max(axis=(0, 1)),
                    terminal_return=normalized[-1, -1] / 100. - 1.)


class StressMarket(LongMarket):
    """Explicitly select the archived imposed-event generator."""
    def __init__(self, seed, histories, sessions, *, issue_at_close=False):
        super().__init__(seed,histories,sessions,issue_at_close=issue_at_close,stress=True)
