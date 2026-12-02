"""Compatibility entry point for diagnostic_market."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.diagnostic_market')
