"""Compatibility entry point for final_daily_close_figures."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'reporting.final_daily_close_figures')
