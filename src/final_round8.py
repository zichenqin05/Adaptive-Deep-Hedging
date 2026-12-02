"""Compatibility entry point for final_round8."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.final_round8')
