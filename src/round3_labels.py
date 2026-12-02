"""Compatibility entry point for round3_labels."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.round3_labels')
