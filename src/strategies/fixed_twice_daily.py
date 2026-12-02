"""A · At minutes 0 and 195, execute the holdings layer target automatically."""
from engine.replay import IssuePolicy

POLICY = IssuePolicy('fixed_auto', clock='twice_daily', guarantee_schedule=True, automatic_fill=True)
