"""Compatibility entry point for policy."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'engine.policy')
