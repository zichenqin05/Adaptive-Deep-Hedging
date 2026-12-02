"""Matched two-clock market with three siblings for each intraday shock."""
import numpy as np
import pandas as pd

from diagnostic_market import Market
from market import MINUTES

SPLITS = {'smoke': ([9001], 2), 'development': ([9101, 9102], 12),
          'validation': ([9201, 9202], 16), 'final': ([9301, 9302, 9303, 9304], 28)}
CLOCKS = ('between', 'spans')
BRANCHES = ('persistent', 'half', 'full')
DEPTH = dict(persistent=0.0, half=0.5, full=1.0)
DIRECTIONS = ('up','down')
SCHEDULE = 195


class Round4Background(Market):
    splits = SPLITS


class ClockMarket:
    splits = SPLITS
    background_type = Round4Background

    def __init__(self, contract, split):
        self.c = contract
        self.seeds, self.n = self.splits[split]
        self.block = len(self.seeds) * self.n
        self.background = self.background_type(contract, split)
        b = self.block
        base = self.background.info
        ordinary = base.iloc[:6*b].copy()
        ordinary['clock'], ordinary['branch'], ordinary['direction'] = 'none', 'none', 'none'
        ordinary['shock_minute'], ordinary['fork_minute'] = -1, -1
        info = [ordinary]
        for i, direction in enumerate(DIRECTIONS):
            parents = base.iloc[(6+i)*b:(7+i)*b]
            for clock in CLOCKS:
                frame = parents.copy()
                duration = frame.delay.to_numpy()
                shift = frame.path.to_numpy() % 5
                if clock == 'between':
                    early = (frame.path.to_numpy() % 2 == 0)
                    first = np.where(early, SCHEDULE-duration-7-shift, SCHEDULE+9+shift)
                else:
                    first = SCHEDULE-duration//2 + shift - 2
                for branch in BRANCHES:
                    cell = frame.copy()
                    cell['scenario'] = (f'intraday_{direction}' if branch=='persistent' else
                                        ('rally_reversal' if direction=='up' else 'selloff_recovery'))
                    cell['clock'], cell['branch'], cell['direction'] = clock, branch, direction
                    cell['shock_minute'], cell['fork_minute'] = first, first+duration
                    info.append(cell)
        self.info = pd.concat(info,ignore_index=True)
        self.info['parent'] = self.info[['family','seed','path']].astype(str).agg('/'.join,axis=1)
        self.info['account'] = np.arange(len(self.info))
        self.variance = np.r_[self.background.variance[:6*b], np.repeat(contract.variance,12*b)]
        self.size = len(self.info)
        self.prefix_pairs = []
        for block in (6,9,12,15):
            for shift in (1,2):
                self.prefix_pairs.append((slice(block*b,(block+1)*b), slice((block+shift)*b,(block+shift+1)*b)))
        eligible = np.flatnonzero(self.info.iloc[9*b:10*b].magnitude.eq(.30).to_numpy())
        assert split=='smoke' or len(eligible)
        self.timeline = np.arange(9*b,12*b,b) + (eligible[0] if len(eligible) else 0)
        self.has_event = self.info.clock.ne('none').to_numpy()
        self.event_days = self.info.event_day.to_numpy()
        self.onset = self.info.shock_minute.to_numpy()
        self.fork = self.info.fork_minute.to_numpy()

    def sessions(self):
        c,b = self.c,self.block
        dt = c.year_per_day/MINUTES
        shock = np.log1p(self.info.magnitude * self.info.direction.map({'up':1,'down':-1,'none':0})).to_numpy()
        depth = self.info.branch.map({**DEPTH,'none':0}).to_numpy()
        streams = [[np.random.default_rng([seed,family,1]) for seed in self.seeds] for family in (6,7)]
        prev = np.full(12*b,c.spot)
        for day, old_prev, old_prices in self.background.sessions():
            noise = [np.concatenate([rng.standard_normal((MINUTES,self.n)) for rng in family],axis=1)
                     for family in streams]
            common = np.concatenate([np.tile(z,(1,6)) for z in noise],axis=1)
            increments = np.vstack([np.zeros(12*b), common*np.sqrt(c.variance*dt)-0.5*c.variance*dt])
            columns = np.flatnonzero(self.event_days[6*b:]==day)
            full = columns+6*b
            increments[self.onset[full],columns] += shock[full]
            increments[self.fork[full],columns] -= shock[full]*depth[full]
            prices = prev*np.exp(np.cumsum(increments,axis=0))
            yield day, np.r_[old_prev[:6*b],prev], np.column_stack([old_prices[:,:6*b],prices])
            prev = prices[-1].copy()

    def verify_design(self):
        g = self.info[self.has_event]
        between = g.clock.eq('between')
        spans = ~between
        assert not (g[['shock_minute','fork_minute']]==SCHEDULE).any().any()
        assert ((g.loc[between,'fork_minute']<SCHEDULE) | (g.loc[between,'shock_minute']>SCHEDULE)).all()
        assert ((g.loc[spans,'shock_minute']<SCHEDULE)&(g.loc[spans,'fork_minute']>SCHEDULE)).all()
        assert g.groupby('parent').size().eq(6).all()
        assert g.groupby('parent')[['event_day','delay','magnitude']].nunique().eq(1).to_numpy().all()
        b = self.block
        # Compare observed log-returns after removing the designed interventions.
        for day,previous,prices in self.sessions():
            observed = np.log(prices[:,6*b:]/np.vstack([previous[6*b:],prices[:-1,6*b:]]))
            for direction,sign in [('up',1),('down',-1)]:
                group = g[g.direction==direction]
                rows = group.account.to_numpy()-6*b
                day_mask = group.event_day.eq(day).to_numpy()
                idx = np.flatnonzero(day_mask)
                impact = np.log1p(sign*group.magnitude.to_numpy())
                cell = observed[:,rows].copy()
                cell[group.shock_minute.to_numpy()[idx],idx] -= impact[idx]
                cell[group.fork_minute.to_numpy()[idx],idx] += impact[idx]*group.branch.map(DEPTH).to_numpy()[idx]
                common = cell.reshape(MINUTES+1,6,b)
                np.testing.assert_allclose(common,np.broadcast_to(common[:,:1,:],common.shape),atol=2e-14,rtol=0)
