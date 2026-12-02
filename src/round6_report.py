"""Compatibility entry point for round6_report."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'reporting.round6_report')
