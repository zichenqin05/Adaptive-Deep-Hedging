"""Compatibility entry point for review_results."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward

forward(__name__, 'verification.review_results')
