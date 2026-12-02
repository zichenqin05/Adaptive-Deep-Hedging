"""Compatibility entry point for market."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'engine.market')
