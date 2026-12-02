"""Compatibility entry point for long_horizon_figures."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'reporting.long_horizon_figures')
