"""C · Guarantee 0/195 consultations, route other alerts through Gate 1, and use Gate 2."""
from engine.replay import IssuePolicy

POLICY = IssuePolicy('final', guarantee_schedule=True)
