"""Compatibility entry point for gate2_round3."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.gate2_round3')
