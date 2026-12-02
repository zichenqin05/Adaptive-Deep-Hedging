"""Keep the original module names and script commands callable."""
from importlib import import_module
from pathlib import Path
import runpy
import sys


def forward(name, target):
    source = str(Path(__file__).resolve().parent)
    if source not in sys.path:
        sys.path.insert(0, source)
    if name == '__main__':
        runpy.run_module(target, run_name='__main__', alter_sys=True)
    else:
        sys.modules[name] = import_module(target)
