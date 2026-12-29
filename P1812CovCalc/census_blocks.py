"""Build a receive-location file from census block population data."""

import numpy as np
import pandas as pd

try:
    from P1812CovCalc._config import find_config_path
except ImportError:
    from _config import find_config_path

EARTH_RADIUS_KM = 6371.0088
CHUNK_ROWS = 500_000


def population_file():
    """Return the path of the population CSV beside file_paths.conf."""
    return find_config_path().parent / 'Population' / 'us_hybrid_pop_hh.csv'


def _haversine_km(lat_center, lon_center, lats, lons):
    """Return great-circle distances from the centre in kilometres."""
    lat1 = np.radians(lat_center)
    lat2 = np.radians(lats)
    half_dlat = (lat2 - lat1) / 2.0
    half_dlon = np.radians(lons - lon_center) / 2.0
    chord = (
        np.sin(half_dlat) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(half_dlon) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(chord))


def load_census_blocks(center_lon_lat, radius_km, receive_height_m,
                       source_path=None):
    """Return receive locations for the census blocks within a radius.

    Parameters
    ----------
    center_lon_lat : (float, float)
        (longitude, latitude) of the study centre.
    radius_km : float
        Study radius in kilometres.
    receive_height_m : float
        Receive antenna height above ground in metres.
    source_path : path or None
        Population CSV.  Defaults to :func:`population_file`.

    Returns
    -------
    pandas.DataFrame
        Columns of a receive-location file, with ``site_name`` and
        ``extra_info`` blank, followed by ``population`` and
        ``households``.
    """
    source_path = source_path or population_file()
    lon_c, lat_c = center_lon_lat
    matches = []
    for chunk in pd.read_csv(
        source_path,
        usecols=['lat', 'lon', 'pop', 'hh'],
        chunksize=CHUNK_ROWS,
    ):
        distance = _haversine_km(
            lat_c, lon_c, chunk['lat'].to_numpy(), chunk['lon'].to_numpy(),
        )
        matches.append(chunk.loc[distance <= radius_km])
    blocks = pd.concat(matches, ignore_index=True)

    return pd.DataFrame({
        'site_name': '',
        'extra_info': '',
        'longitude': blocks['lon'],
        'latitude': blocks['lat'],
        'rcv_ant_hgt': receive_height_m,
        'population': blocks['pop'].round().astype(int),
        'households': blocks['hh'].round().astype(int),
    })
