"""Entry point: python -m P1812CovCalc runs Path_data_with_Py1812.py."""

import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(__file__), "Path_data_with_Py1812.py"),
    run_name="__main__",
)
