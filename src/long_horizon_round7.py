"""Compatibility entry point for long_horizon_round7."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.long_horizon_round7')
