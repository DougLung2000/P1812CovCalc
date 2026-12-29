import csv
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

try:
    from P1812CovCalc._config import (
        read_file_paths_conf,
        resolve_pattern_path,
    )
except ImportError:
    from _config import read_file_paths_conf, resolve_pattern_path

_cfg = read_file_paths_conf()
_paths = _cfg['paths'] if 'paths' in _cfg else {}  # noqa: SIM401
if _paths.get('study_folder'):
    _cfg.read(Path(_paths['study_folder']) / 'transmitter.conf')


def load_pattern_csv(file_path, verbose=True):
    """Loads a two-column CSV file and returns sorted angles and corresponding field values."""
    angles, fields = [], []
    file_path = resolve_pattern_path(file_path)
    if verbose:
        print(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with open(file_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                angles.append(float(row[0]))
                fields.append(float(row[1]))

    angles, fields = np.array(angles), np.array(fields)
    sort_indices = np.argsort(angles)
    return angles[sort_indices], fields[sort_indices]


def global_to_local_compass_angles(global_heading, global_el, antenna_tilt_heading, tilt_down):
    """Transforms global compass coordinates into the local frame of a tilted antenna."""
    # Convert all inputs to radians
    hdg_g = np.radians(global_heading)
    el_g = np.radians(global_el)
    ant_hdg = np.radians(antenna_tilt_heading)
    t_dn = np.radians(-tilt_down)

    # 1. Convert Compass Target Direction into a 3D Cartesian Unit Vector
    x_g = np.cos(el_g) * np.cos(hdg_g)
    y_g = np.cos(el_g) * np.sin(hdg_g)
    z_g = np.sin(el_g)
    v_global = np.array([x_g, y_g, z_g])

    # 2. Build Passive Rotation Matrices
    R_z = np.array([
        [np.cos(-ant_hdg), -np.sin(-ant_hdg), 0],
        [np.sin(-ant_hdg),  np.cos(-ant_hdg), 0],
        [0,                 0,                1]
    ])

    R_y = np.array([
        [np.cos(t_dn),  0,  np.sin(t_dn)],
        [0,             1,  0            ],
        [-np.sin(t_dn), 0,  np.cos(t_dn)]
    ])

    # Combine rotations: undo target heading shift, then adjust for mechanical pitch down
    v_local = R_y @ (R_z @ v_global)

    # 3. Convert Cartesian Local Vector back to Compass Spherical Angles
    x_l, y_l, z_l = v_local[0], v_local[1], v_local[2]
    
    local_el_rad = np.arcsin(np.clip(z_l, -1.0, 1.0))
    local_hdg_rad = np.arctan2(y_l, x_l)
    
    if local_hdg_rad < 0:
        local_hdg_rad += 2 * np.pi

    return np.degrees(local_hdg_rad), np.degrees(local_el_rad)


def get_tilted_field_cubic(
    global_heading, global_elevation,
    antenna_tilt_heading, tilt_down_angle,
    azimuth_file=None,
    elevation_file=None,
    verbose=True,
    az_data=None,
    el_data=None,
):
    """Calculates relative field strength using smooth Cubic Spline interpolation.

    az_data / el_data: optional pre-loaded (angles, fields) tuples from
    load_pattern_csv; when supplied, the CSV files are not read again.
    """
    # 1. Load pattern files (skip if pre-loaded data was supplied)
    if az_data is not None:
        az_angles, az_fields = az_data
    else:
        if azimuth_file is None:
            azimuth_file = _paths.get('azimuth_pattern') or _cfg.get(
                'transmitter', 'azimuth_pattern', fallback=None,
            )
        az_angles, az_fields = load_pattern_csv(azimuth_file, verbose=verbose)

    if el_data is not None:
        el_angles, el_fields = el_data
    else:
        if elevation_file is None:
            elevation_file = _paths.get('elevation_pattern') or _cfg.get(
                'transmitter', 'elevation_pattern', fallback=None,
            )
        el_angles, el_fields = load_pattern_csv(elevation_file, verbose=verbose)

    # 2. Compute local compass angles.
    # global_elevation uses positive=depression; global_to_local_compass_angles
    # expects positive=above-horizontal, so negate on input and output.
    local_hdg, local_el = global_to_local_compass_angles(
        global_heading, -global_elevation, antenna_tilt_heading, tilt_down_angle
    )
    # Convert local_el back to the CSV convention: positive = depression.
    lookup_el = -local_el
    if verbose:
        print("lookup_el = ", lookup_el)

    # 3. Handle data boundary constraints safely
    if lookup_el < np.min(el_angles) or lookup_el > np.max(el_angles):
        return {'azimuth': 0.0, 'elevation': 0.0, 'combined': 0.0}

    # 4. Cubic Spline Interpolation for Azimuth (with wrap-around handling)
    # To handle 360° periodic wrapping smoothly in cubic space, pad the boundaries
    if az_angles[0] == 0 and az_angles[-1] != 360:
        # Append the 0 degree value as 360 degrees to close the circle loop
        extended_az = np.append(az_angles, 360.0)
        extended_fields = np.append(az_fields, az_fields[0])
    else:
        extended_az = az_angles
        extended_fields = az_fields

    # FIXED: Removed the trailing [3] and [1] brackets
    az_spline = CubicSpline(extended_az, extended_fields, bc_type='periodic')
    el_spline = CubicSpline(el_angles, el_fields, bc_type='not-a-knot')

    # Evaluate the curves at fractional target coordinates
    E_az = float(az_spline(local_hdg))
    E_el = float(el_spline(lookup_el))

    # Clamp outputs to avoid any mathematical overshoot drops below zero near nulls
    E_az = max(0.0, E_az)
    E_el = max(0.0, E_el)
    if verbose:
        print(E_az, E_el)

    return {'azimuth': E_az, 'elevation': E_el, 'combined': E_az * E_el}

# --- Execution Demonstration Code ---
if __name__ == "__main__":

    # Querying a precise fractional target coordinate
    g_hdg, g_el = 222.06, 3.622
    ant_tilt_heading, ant_tilt = 220.0, 1.0

    result = get_tilted_field_cubic(g_hdg, g_el, ant_tilt_heading, ant_tilt)

    print("=== Advanced Cubic Spline Interpolation Output ===")
    print(f"Target Coordinate Query : Heading {g_hdg}°, Elevation {g_el}°")
    print(f"Antenna Mount Profile   : Tilt heading {ant_tilt_heading}°, Tilted Down {ant_tilt}°")
    print("--------------------------------------------------")
    print(f"Azimuth pattern field   : {result['azimuth']:.6f}")
    print(f"Elevation pattern field : {result['elevation']:.6f}")
    print(f"Combined relative field : {result['combined']:.6f}")
