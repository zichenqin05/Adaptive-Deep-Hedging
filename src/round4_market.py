"""Compatibility entry point for round4_market."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.round4_market')
