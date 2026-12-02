"""Compatibility entry point for holdings_round6."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.holdings_round6')
