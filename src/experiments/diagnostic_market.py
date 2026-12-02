"""Predeclared split and synthetic market families for the decision layer audit."""
import numpy as np
import pandas as pd

from market import MINUTES

SCENARIOS = ('quiet', 'choppy', 'gradual_rise', 'gradual_fall', 'gap_up', 'gap_down',
             'intraday_up', 'intraday_down', 'rally_reversal', 'selloff_recovery')
FAMILIES = (0, 1, 2, 3, 4, 5, 6, 7, 6, 7)
SPLITS = {'train': ([4101, 4102], 8), 'validation': ([5101, 5102], 8),
          'heldout': ([6101, 6102, 6103, 6104], 24)}
REFERENCE_SIZE = 1024
TIE = 0.001
CRITERIA = dict(gate1_workload_fraction_tolerance=0.02, min_local_gain=0.0005,
                max_terminal_es_increase=0.10, max_fee_increase=0.02, max_call_increase=5,
                bootstrap_draws=2000, bootstrap_seed=8191)


class Market:
    """Correlated branches reuse their complete parent diffusion and first shock."""
    splits = SPLITS

    def __init__(self, contract, split):
        self.c = contract
        self.split = split
        seeds, n = self.splits[split]
        self.block = len(seeds) * n
        self.days = contract.days
        self.variance = np.repeat([contract.variance * (4 if s == 'choppy' else 1)
                                   for s in SCENARIOS], self.block)
        info, generators = [], {}
        for scenario, family in zip(SCENARIOS, FAMILIES):
            for seed in seeds:
                key = family, seed
                generators[key] = np.random.default_rng([seed, family, 1])
                design = np.random.default_rng([seed, family, 2])
                for path in range(n):
                    day = int(design.choice([3, 10, 20, 28]))
                    minute = int(design.choice([43, 116, 228, 301]))
                    magnitude = float(design.choice([0.04, 0.08, 0.15, 0.30]))
                    delay = int(design.choice([12, 27, 46]))
                    info.append((scenario, family, seed, path, day, minute, magnitude, delay))
        self.info = pd.DataFrame(info, columns=['scenario','family','seed','path','event_day',
                                                'shock_minute','magnitude','delay'])
        self.generators = generators
        self.seeds, self.n = seeds, n
        self.size = len(info)

    def sessions(self):
        c, b, n = self.c, self.block, self.n
        dt = c.year_per_day / MINUTES
        close = np.full(self.size, c.spot)
        info = self.info
        days, minutes = info.event_day.to_numpy(), info.shock_minute.to_numpy()
        amounts, delays = info.magnitude.to_numpy(), info.delay.to_numpy()
        for day in range(c.days):
            normal = {key: rng.normal(size=(MINUTES, n)) for key, rng in self.generators.items()}
            z = np.concatenate([normal[f, seed] for f in FAMILIES for seed in self.seeds], axis=1)
            increments = z * np.sqrt(self.variance * dt) - self.variance * dt / 2
            increments = np.vstack([np.zeros(self.size), increments])
            for i, name in enumerate(SCENARIOS):
                idx = np.flatnonzero(days[i*b:(i+1)*b] == day) + i*b
                if not len(idx) or name == 'quiet':
                    continue
                if name == 'choppy':
                    increments[1:, idx] += (1 - 2 * (np.arange(MINUTES)//20 % 2))[:,None] * 0.0007
                elif name.startswith('gradual'):
                    sign = 1 if name.endswith('rise') else -1
                    increments[1:, idx] += np.log1p(sign * amounts[idx]) / MINUTES
                else:
                    sign = 1 if name in ('gap_up','intraday_up','rally_reversal') else -1
                    first = 0 if name.startswith('gap') else minutes[idx]
                    jump = np.log1p(sign * amounts[idx])
                    increments[first, idx] += jump
                    if name in ('rally_reversal','selloff_recovery'):
                        increments[minutes[idx]+delays[idx], idx] -= jump
            prices = close * np.exp(np.cumsum(increments,axis=0))
            yield day, close, prices
            close = prices[-1].copy()

    def check_design(self):
        """Strip known diffusion and check each deterministic stress independently."""
        base = type(self)(self.c, self.split)
        info = self.info
        slots = np.arange(MINUTES + 1)[:,None]
        for (day, prior, prices) in self.sessions():
            observed = np.log(prices / np.vstack([prior, prices[:-1]]))
            normal = {k:rng.normal(size=(MINUTES,self.n)) for k,rng in base.generators.items()}
            for i, (s, f) in enumerate(zip(SCENARIOS, FAMILIES)):
                sl = slice(i*self.block, (i+1)*self.block)
                group = info.iloc[sl]
                var = self.variance[sl]
                dt = self.c.year_per_day / MINUTES
                diffusion = np.concatenate([normal[f, seed] for seed in self.seeds], axis=1)
                residual = observed[:,sl].copy()
                residual[1:] -= diffusion*np.sqrt(var*dt) - var*dt/2
                want = np.zeros_like(residual)
                at = group.event_day.to_numpy() == day
                magnitude = group.magnitude.to_numpy()
                when = group.shock_minute.to_numpy()
                if s == 'choppy':
                    want[1:,at] = ((-1.)**(np.arange(MINUTES)//20))[:,None]*0.0007
                elif s.startswith('gradual'):
                    want[1:,at] = np.log1p(magnitude[at]*(1 if s.endswith('rise') else -1))/MINUTES
                elif s != 'quiet':
                    signed = magnitude * (1 if s in ('intraday_up','rally_reversal','gap_up') else -1)
                    first = np.zeros_like(when) if s.startswith('gap') else when
                    want = (slots == first) * (at * np.log1p(signed))
                    if s in ('rally_reversal','selloff_recovery'):
                        want -= (slots == when+group.delay.to_numpy()) * (at * np.log1p(signed))
                np.testing.assert_allclose(residual, want, atol=1e-12, rtol=0)
