"""Compatibility entry point for run_pilot."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'experiments.run_pilot')
