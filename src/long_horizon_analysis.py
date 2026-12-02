"""Compatibility entry point for long_horizon_analysis."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'reporting.long_horizon_analysis')
