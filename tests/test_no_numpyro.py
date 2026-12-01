"""gauss_flows imports without NumPyro: its bridges live in pyrox_flows."""

import subprocess
import sys


def test_import_does_not_load_numpyro():
    code = (
        "import sys, gauss_flows; "
        "assert 'numpyro' not in sys.modules, sorted("
        "m for m in sys.modules if m.startswith('numpyro'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
