"""Compatibility entry point for round3_report."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'reporting.round3_report')
