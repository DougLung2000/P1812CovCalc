"""P1812CovCalc — ITU-R P.1812 path loss and field strength calculation.  # noqa: N999

Run `python -m P1812CovCalc` to execute the full path-loss workflow.
"""

from P1812CovCalc.path_data_with_py1812 import (
    clutter_to_height,
    extract_elevation_along_path,
    find_tif_tiles,
    get_land_use,
    get_or_create_nlcd_tile_cache,
    get_study_nlcd_from_tile_caches,
)

__all__ = [
    "clutter_to_height",
    "extract_elevation_along_path",
    "find_tif_tiles",
    "get_land_use",
    "get_or_create_nlcd_tile_cache",
    "get_study_nlcd_from_tile_caches",
]
__version__ = "0.1.0"