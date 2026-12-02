# Lets `pytest part_b/tests` import the `sentiment` package from part_b/.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
