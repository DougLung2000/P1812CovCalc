"""Generate a uniform grid of receive locations within a circular study area.

Writes ``receive_locations (calculated).csv`` to the study folder defined in
``file_paths.conf``.  Existing ``receive_locations.csv`` files are never
overwritten.

Usage (command line)::

    python -m P1812CovCalc.generate_receive_locations
    python -m P1812CovCalc.generate_receive_locations --spacing 500 --radius 100
    python -m P1812CovCalc.generate_receive_locations --lon -118.065 --lat 34.225

Defaults
--------
point_spacing   : 1000 m
study_radius_km : 161 km
study_coordinates: site_lon_lat from transmitter.conf
receive_height_m : 2.4 m
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from pyproj import Proj, Transformer

try:
    from P1812CovCalc._config import read_file_paths_conf
except ImportError:
    from _config import read_file_paths_conf

DEFAULT_SPACING_M = 500
DEFAULT_RADIUS_KM = 85
DEFAULT_RCV_HGT_M = 3.1


def _read_site_lonlat():
    """Return (longitude, latitude) from transmitter.conf via file_paths.conf."""
    _cfg = read_file_paths_conf()
    _paths = _cfg['paths'] if 'paths' in _cfg else {}  # noqa: SIM401
    study_folder = Path(_paths['study_folder'])
    _cfg.read(study_folder / 'transmitter.conf')
    if 'transmitter' not in _cfg or 'site_lon_lat' not in _cfg['transmitter']:
        raise ValueError(
            f'transmitter.conf not found or missing site_lon_lat in '
            f'{study_folder}'
        )
    lon_s, lat_s = _cfg['transmitter']['site_lon_lat'].split(',')
    return float(lon_s), float(lat_s)


def generate_receive_locations(
    point_spacing=None,
    study_radius_km=None,
    study_coordinates=None,
    receive_height_m=DEFAULT_RCV_HGT_M,
):
    """Return a list of (longitude, latitude) grid points within the study area.

    Parameters
    ----------
    point_spacing : float or None
        Grid spacing in metres.  Defaults to 1000 m.
    study_radius_km : float or None
        Study area radius in kilometres.  Defaults to 161 km.
    study_coordinates : (float, float) or None
        (longitude, latitude) of the study centre.  Defaults to
        ``site_lon_lat`` from ``transmitter.conf``.
    receive_height_m : float
        Receive antenna height above ground (metres) written to the CSV.

    Returns
    -------
    list of (float, float)
        (longitude, latitude) pairs inside the circular study area.
    """
    if point_spacing is None:
        point_spacing = DEFAULT_SPACING_M
    if study_radius_km is None:
        study_radius_km = DEFAULT_RADIUS_KM
    if study_coordinates is None:
        study_coordinates = _read_site_lonlat()

    lon_c, lat_c = study_coordinates
    radius_m = study_radius_km * 1000.0

    # Azimuthal equidistant projection centred on the study point.
    # In this projection, distances from the origin are exact metres.
    proj_ae = Proj(proj='aeqd', lat_0=lat_c, lon_0=lon_c, datum='WGS84')
    to_wgs84 = Transformer.from_proj(proj_ae, 'EPSG:4326', always_xy=True)

    offsets = np.arange(-radius_m, radius_m + point_spacing, point_spacing)
    coords = []
    for y in offsets:
        for x in offsets:
            if x * x + y * y <= radius_m ** 2:
                lon, lat = to_wgs84.transform(x, y)
                coords.append((round(lon, 8), round(lat, 8)))

    return coords


def write_receive_locations(
    point_spacing=None,
    study_radius_km=None,
    study_coordinates=None,
    receive_height_m=DEFAULT_RCV_HGT_M,
    output_path=None,
):
    """Generate the grid and write ``receive_locations (calculated).csv``.

    Parameters mirror :func:`generate_receive_locations`.  ``output_path``
    overrides the default destination inside the study folder.
    """
    if point_spacing is None:
        point_spacing = DEFAULT_SPACING_M
    if study_radius_km is None:
        study_radius_km = DEFAULT_RADIUS_KM
    if study_coordinates is None:
        study_coordinates = _read_site_lonlat()

    if output_path is None:
        _cfg2 = read_file_paths_conf()
        _p2 = _cfg2['paths'] if 'paths' in _cfg2 else {}  # noqa: SIM401
        study_folder = Path(_p2['study_folder'])
        output_path = study_folder / 'receive_locations (calculated).csv'

    coords = generate_receive_locations(
        point_spacing=point_spacing,
        study_radius_km=study_radius_km,
        study_coordinates=study_coordinates,
        receive_height_m=receive_height_m,
    )

    with open(output_path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['site_name', 'extra_info', 'longitude', 'latitude', 'rcv_ant_hgt'])
        for i, (lon, lat) in enumerate(coords, start=1):
            writer.writerow(['', i, lon, lat, receive_height_m])

    print(
        f'Wrote {len(coords):,} locations '
        f'({point_spacing} m spacing, {study_radius_km} km radius) '
        f'to {output_path}'
    )
    return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate a uniform receive-location grid.',
    )
    parser.add_argument(
        '--spacing', type=float, default=None,
        metavar='METRES',
        help=f'Grid point spacing in metres (default {DEFAULT_SPACING_M})',
    )
    parser.add_argument(
        '--radius', type=float, default=None,
        metavar='KM',
        help=f'Study area radius in km (default {DEFAULT_RADIUS_KM})',
    )
    parser.add_argument(
        '--lon', type=float, default=None,
        metavar='DEG',
        help='Study centre longitude (default: site_lon_lat from transmitter.conf)',
    )
    parser.add_argument(
        '--lat', type=float, default=None,
        metavar='DEG',
        help='Study centre latitude (default: site_lon_lat from transmitter.conf)',
    )
    parser.add_argument(
        '--height', type=float, default=DEFAULT_RCV_HGT_M,
        metavar='METRES',
        help=f'Receive antenna height AGL in metres (default {DEFAULT_RCV_HGT_M})',
    )
    args = parser.parse_args()

    _coords = None
    if args.lon is not None and args.lat is not None:
        _coords = (args.lon, args.lat)
    elif args.lon is not None or args.lat is not None:
        parser.error('--lon and --lat must be supplied together')

    write_receive_locations(
        point_spacing=args.spacing,
        study_radius_km=args.radius,
        study_coordinates=_coords,
        receive_height_m=args.height,
    )
