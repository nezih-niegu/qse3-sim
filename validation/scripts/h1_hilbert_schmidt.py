"""H1: Hilbert-Schmidt checks (paper Sec. 10).  python scripts/h1_hilbert_schmidt.py [horizon_km]

Writes results/hs_results.pkl; then run scripts/make_h1_figures.py for the figure, table and macros.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qvalid"))
runpy.run_path(str(ROOT / "qvalid" / "hs_entanglement.py"), run_name="__main__")
