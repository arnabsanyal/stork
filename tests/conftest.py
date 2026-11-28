import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CHAMELEON_ROOT = os.environ.get("CHAMELEON_ROOT", "third_party/Chameleon")
