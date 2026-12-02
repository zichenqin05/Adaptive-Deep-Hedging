"""Compatibility entry point for round5_precision."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.round5_precision')
