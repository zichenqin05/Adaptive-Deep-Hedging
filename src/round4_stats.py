"""Compatibility entry point for round4_stats."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.round4_stats')
