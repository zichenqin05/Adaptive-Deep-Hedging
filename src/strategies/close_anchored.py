"""D · Consult at eligible closes, otherwise require alerts. Gate 2 can decline either route."""
from engine.replay import IssuePolicy

POLICY = IssuePolicy('close_anchored', clock='close_adaptive')
