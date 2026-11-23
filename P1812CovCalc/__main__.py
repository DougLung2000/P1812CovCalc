"""Entry point: python -m P1812CovCalc runs path_data_with_py1812.py."""

import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(__file__), "path_data_with_py1812.py"),
    run_name="__main__",
)
