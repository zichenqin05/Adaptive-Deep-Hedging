"""Compatibility entry point for long_horizon_market."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'engine.long_horizon_market')
