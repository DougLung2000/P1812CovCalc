import configparser
import csv
import datetime
import glob
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.shutil as rasterio_shutil
from Py1812 import P1812
from pyproj import Geod, Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge as rasterio_merge
from rasterio.transform import from_bounds, rowcol
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.warp import transform as warp_transform

# --- Configuration ---
_cfg = configparser.ConfigParser()
_cfg.read(Path(__file__).parent.parent / 'file_paths.conf')
study_folder = Path(_cfg['paths']['study_folder'])
_cfg.read(study_folder / 'transmitter.conf')
tif_dir = _cfg['paths']['tif_dir']
LU_file = _cfg['paths']['lu_file']
Clutter_height_lookup = _cfg['paths']['clutter_height_lookup']

# transmitter.conf is required; set a flag so __main__ can re-prompt if missing
_transmitter_conf_ok = 'transmitter' in _cfg
if _transmitter_conf_ok:
    _lon, _lat = _cfg['transmitter']['site_lon_lat'].split(',')
    start_point = (float(_lon), float(_lat))

    # Path — may not exist yet; __main__ will prompt the user to create it if needed
    try:
        with open(
            study_folder / 'input' / 'receive_locations.csv', newline=''
        ) as _f:
            _row = next(csv.DictReader(_f))
        end_point = (float(_row['longitude']), float(_row['latitude']))
        hrg = float(_row['rcv_ant_hgt'])
    except FileNotFoundError:
        end_point = None
        hrg = None
    interval = int(_cfg['transmitter'].get('path_interval_m', 100))
    climatic_zone = int(_cfg['transmitter'].get('climatic_zone', 4))

    # Facility
    f = float(_cfg['transmitter']['frequency_ghz'])
    htg = float(_cfg['transmitter']['antenna_height_agl_m'])
    pol = int(_cfg['transmitter'].get('polarisation', 1))
    pL = float(_cfg['transmitter'].get('location_percentage', 50))
    sigmaL = float(_cfg['transmitter'].get('location_variability_db', 5.5))
    Ptx = float(_cfg['transmitter']['erp_kw'])
    ant_tilt_heading = float(_cfg['transmitter']['antenna_tilt_heading_deg'])
    ant_tilt = float(_cfg['transmitter']['antenna_tilt_down_deg'])
    p = float(_cfg['transmitter'].get('time_percentage', 50))
    no_clutter = (
        _cfg['transmitter'].get('run_without_clutter', 'no').strip().lower() == 'yes'
    )
    output_gpkg = (
        _cfg['transmitter'].get('output_gpkg', 'no').strip().lower() == 'yes'
    )
else:
    start_point = end_point = hrg = None
    interval = climatic_zone = f = htg = pol = pL = sigmaL = None
    Ptx = ant_tilt_heading = ant_tilt = p = None
    no_clutter = False
    output_gpkg = False
# Clutter is zeroed within this distance of the receive end of every path.
_CLUTTER_CLEAR_END_KM = 0.150


def find_tif_tiles(tif_dir, start_lonlat, end_lonlat):
    """Return sorted list of USGS 1-arc-second DEM tile paths covering the path.

    Tiles are named USGS_1_n{N}w{W}_*.tif where N,W are the northwest corner
    of the 1x1-degree grid cell (N = north latitude, W = west longitude).
    """
    lons = [start_lonlat[0], end_lonlat[0]]
    lats = [start_lonlat[1], end_lonlat[1]]
    tif_dir = Path(tif_dir)
    tiles = []
    for tile_lat in range(math.ceil(min(lats)), math.ceil(max(lats)) + 1):
        for tile_lon in range(math.ceil(-max(lons)), math.ceil(-min(lons)) + 1):
            pattern = str(tif_dir / f'USGS_1_n{tile_lat}w{tile_lon:03d}_*.tif')
            matches = glob.glob(pattern)
            if not matches:
                raise FileNotFoundError(
                    f'No USGS DEM tile found for n{tile_lat}w{tile_lon:03d} in {tif_dir}'
                )
            tiles.extend(sorted(matches))
    return tiles


def extract_elevation_along_path(tif_paths, start_lonlat, end_lonlat, interval_meters, verbose=True, tif_cache=None):
    """Extracts elevation from one or more GeoTIFFs at regular intervals along a path.

    tif_paths: a single file path or list of paths (multiple tiles are merged).
    Inputs must be in (Longitude, Latitude) decimal degrees format.
    tif_cache: optional dict for caching raster data across calls; populated on first
    use and reused for paths that share the same tile set.
    """
    if isinstance(tif_paths, (str, Path)):
        tif_paths = [tif_paths]

    # 1. Setup Geod for highly accurate ellipsoidal distance (WGS84)
    geod = Geod(ellps="WGS84")

    lon1, lat1 = start_lonlat[0], start_lonlat[1]
    lon2, lat2 = end_lonlat[0], end_lonlat[1]

    _, _, total_distance = geod.inv(lon1, lat1, lon2, lat2)

    # 2. Generate regular distance intervals
    distances = np.arange(0, total_distance, interval_meters)
    if len(distances) == 0 or distances[-1] < total_distance:
        distances = np.append(distances, total_distance)

    if verbose:
        print(f"Calculated Path Distance: {total_distance / 1000:.2f} km")
        print(f"Sampling {len(distances)} positions...")

    _npts = len(distances) - 2
    path_coords = geod.npts(lon1, lat1, lon2, lat2, npts=_npts) if _npts > 0 else []
    all_lons = [lon1] + [p[0] for p in path_coords] + [lon2]
    all_lats = [lat1] + [p[1] for p in path_coords] + [lat2]

    # 3. Load elevation raster (merge tiles if more than one); use cache if provided
    cache_key = tuple(sorted(str(p) for p in tif_paths))
    if tif_cache is not None and cache_key in tif_cache:
        elevation_data, tif_crs, tif_transform, tif_height, tif_width = (
            tif_cache[cache_key]
        )
    elif len(tif_paths) == 1:
        with rasterio.open(tif_paths[0]) as src:
            elevation_data = src.read(1)
            tif_crs = src.crs
            tif_transform = src.transform
            tif_height, tif_width = src.height, src.width
        if tif_cache is not None:
            tif_cache[cache_key] = (
                elevation_data, tif_crs, tif_transform, tif_height, tif_width
            )
    else:
        datasets = [rasterio.open(p) for p in tif_paths]
        try:
            merged, tif_transform = rasterio_merge(datasets)
            elevation_data = merged[0]
            tif_crs = datasets[0].crs
            tif_height, tif_width = elevation_data.shape
        finally:
            for ds in datasets:
                ds.close()
        if tif_cache is not None:
            tif_cache[cache_key] = (
                elevation_data, tif_crs, tif_transform, tif_height, tif_width
            )

    geo_to_tif = Transformer.from_crs("EPSG:4326", tif_crs, always_xy=True)

    test_x, test_y = geo_to_tif.transform(lon1, lat1)
    test_row, test_col = rowcol(tif_transform, test_x, test_y)
    if verbose:
        print(f"DEM Image Dimensions: Height={tif_height}, Width={tif_width}")
        print(f"Mapped Start Pixel -> Row: {test_row}, Col: {test_col}")
    if not (0 <= test_row < tif_height and 0 <= test_col < tif_width):
        print("WARNING: Start coordinates map outside the DEM boundaries.\n")

    # 4. Extract elevation along the route
    extracted_data = []
    for i, dist in enumerate(distances):
        lon_deg = all_lons[i]
        lat_deg = all_lats[i]

        tif_x, tif_y = geo_to_tif.transform(lon_deg, lat_deg)
        r, c = rowcol(tif_transform, tif_x, tif_y)

        if 0 <= r < tif_height and 0 <= c < tif_width:
            val = elevation_data[r, c]
        else:
            val = np.nan

        extracted_data.append({
            "Distance_KM": dist / 1000,
            "Longitude_DD": lon_deg,
            "Latitude_DD": lat_deg,
            "Elevation": val,
        })

    return pd.DataFrame(extracted_data)

# --- Add NLCD data and height ---

def get_land_use(LU_file, path_df, nlcd_data_cache=None):
    """Sample land-use codes along path_df from an NLCD raster.

    nlcd_data_cache: optional dict keyed by str(LU_file); populated on first
    use and reused across calls that share the same NLCD tile.
    """
    lu_key = str(LU_file)
    if nlcd_data_cache is not None and lu_key in nlcd_data_cache:
        raster_data, transform, raster_crs = nlcd_data_cache[lu_key]
    else:
        with rasterio.open(LU_file) as src:
            raster_data = src.read(1)
            transform = src.transform
            raster_crs = src.crs
        if nlcd_data_cache is not None:
            nlcd_data_cache[lu_key] = (raster_data, transform, raster_crs)

    x_native, y_native = warp_transform(
        "EPSG:4326",
        raster_crs,
        path_df["Longitude_DD"].tolist(),
        path_df["Latitude_DD"].tolist()
    )
    row_idx, col_idx = rowcol(transform, x_native, y_native)
    height, width = raster_data.shape
    path_df["Land_Use"] = [
        raster_data[r, c] if 0 <= r < height and 0 <= c < width else None
        for r, c in zip(row_idx, col_idx)
    ]
    return path_df

def get_or_create_nlcd_tile_cache(lu_source, dem_path, verbose=True):
    """Return an NLCD cache tile covering the same 1°x1° cell as a DEM tile.

    Cache files are named nlcd_n{N}w{W}.tif and stored in a 'cache/'
    subdirectory next to the NLCD source, so they are reused by any study
    that loads the same DEM tile regardless of study area or bbox.
    """
    dem_stem = Path(dem_path).stem
    _m = re.search(r'(n\d+w\d+)', dem_stem, re.IGNORECASE)
    if _m is None:
        raise ValueError(
            f'Cannot parse DEM tile key (n{{N}}w{{W}}) from: {dem_stem}'
        )
    tile_key = _m.group(1).lower()

    cache_dir = Path(lu_source).parent / 'cache'
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f'nlcd_{tile_key}.tif'

    if cache_file.exists():
        if verbose:
            print(f'Using NLCD tile cache: {cache_file.name}')
        return cache_file

    # Derive 1°x1° extent: n{N}w{W} → lat [N-1, N], lon [-W, -(W-1)]
    lat_n = int(re.search(r'n(\d+)', tile_key).group(1))
    lon_w = int(re.search(r'w(\d+)', tile_key).group(1))
    xmin, xmax = float(-lon_w), float(-(lon_w - 1))
    ymin, ymax = float(lat_n - 1), float(lat_n)

    if verbose:
        print(f'Creating NLCD tile cache: {cache_file.name}')
    dst_crs = 'EPSG:4326'
    with rasterio.open(lu_source) as src:
        default_transform, _, _ = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        res_x = default_transform.a
        res_y = -default_transform.e
        dst_width = max(round((xmax - xmin) / res_x), 1)
        dst_height = max(round((ymax - ymin) / res_y), 1)
        dst_transform = from_bounds(xmin, ymin, xmax, ymax, dst_width, dst_height)
        vrt_options = {
            'crs': dst_crs,
            'transform': dst_transform,
            'width': dst_width,
            'height': dst_height,
            'resampling': Resampling.nearest,
        }
        with WarpedVRT(src, **vrt_options) as vrt:
            rasterio_shutil.copy(
                vrt, str(cache_file), driver='GTiff', COMPRESS='LZW',
            )

    return cache_file


def get_study_nlcd_from_tile_caches(lu_source, dem_tile_paths, verbose=True):
    """Return an NLCD raster covering all DEM tiles needed for a study.

    Builds one nlcd_n{N}w{W}.tif per unique DEM cell (reused across studies),
    then merges them into a combined cache when more than one cell is needed.
    The merged file is also cached and named after its constituent tile keys.
    """
    # Deduplicate by tile key so two files with the same cell but different
    # date suffixes (e.g. USGS_1_n34w119_20231201 vs _20200101) map to one
    # cache.
    seen_keys: dict = {}
    for dem_path in dem_tile_paths:
        dem_stem = Path(dem_path).stem
        _m = re.search(r'(n\d+w\d+)', dem_stem, re.IGNORECASE)
        if _m:
            key = _m.group(1).lower()
            seen_keys.setdefault(key, dem_path)

    tile_cache_files = []
    for _key, _dem_path in sorted(seen_keys.items()):
        tc = get_or_create_nlcd_tile_cache(lu_source, _dem_path, verbose=verbose)
        tile_cache_files.append(tc)

    if len(tile_cache_files) == 1:
        return tile_cache_files[0]

    # Merge multiple tile caches into a single file for this cell combination.
    _keys_sorted = sorted(seen_keys.keys())
    merged_name = 'nlcd_' + '_'.join(_keys_sorted) + '.tif'
    cache_dir = Path(lu_source).parent / 'cache'
    merged_file = cache_dir / merged_name

    if merged_file.exists():
        if verbose:
            print(f'Using merged NLCD cache: {merged_file.name}')
        return merged_file

    if verbose:
        print(
            f'Merging {len(tile_cache_files)} NLCD tile caches'
            f' → {merged_name}'
        )
    _dss = [rasterio.open(p) for p in tile_cache_files]
    try:
        _merged, _tfm = rasterio_merge(_dss)
        _crs = _dss[0].crs
        with rasterio.open(
            merged_file, 'w', driver='GTiff', COMPRESS='LZW',
            height=_merged.shape[1], width=_merged.shape[2],
            count=1, dtype=_merged.dtype, crs=_crs, transform=_tfm,
        ) as _dst:
            _dst.write(_merged[0], 1)
    finally:
        for _ds in _dss:
            _ds.close()

    return merged_file


def clutter_to_height(conversion_file,path_df):
    c2h = {}
    with open(conversion_file, mode="r") as f:
        for item in f:
            key,value = item.split(":",1)            
            c2h[key.strip()] = value.strip()
    path_df["Clutter_Height"] = path_df["Land_Use"].astype(str).map(c2h)
    return(path_df)


# Per-worker caches — each process starts empty and builds its own copy.
_worker_tif_cache: dict = {}
_worker_nlcd_cache: dict = {}
_worker_az_data = None
_worker_el_data = None
_worker_nlcd_file = None


def _worker_init(az_data, el_data, nlcd_file, tif_cache):
    """Called once per worker process to initialise per-process caches.

    tif_cache: pre-loaded DEM raster dict from the main process; workers
    start with tiles already in memory so no per-worker disk reads occur.
    """
    global _worker_az_data, _worker_el_data
    global _worker_tif_cache, _worker_nlcd_cache, _worker_nlcd_file
    _worker_az_data = az_data
    _worker_el_data = el_data
    _worker_tif_cache = tif_cache
    _worker_nlcd_cache = {}
    _worker_nlcd_file = nlcd_file


def _compute_location(args):
    """Compute P.1812 field strength for one location (runs in worker process).

    Returns (idx, fs, el, None) on success or (idx, None, None, reason)
    when the location cannot be computed (missing DEM tile, path too short, etc).
    """
    idx, lon, lat, rcv_ant_hgt = args

    try:
        from P1812CovCalc.az_el_to_rx import analyze_rf_profile
        from P1812CovCalc.tilted_antenna import get_tilted_field_cubic
    except ImportError:
        from az_el_to_rx import analyze_rf_profile
        from tilted_antenna import get_tilted_field_cubic

    try:
        end_pt = (lon, lat)
        tif_files = find_tif_tiles(tif_dir, start_point, end_pt)
        df_pe = extract_elevation_along_path(
            tif_files, start_point, end_pt, interval,
            verbose=False, tif_cache=_worker_tif_cache,
        )
        if no_clutter:
            df_path = df_pe.copy()
            df_path['Land_Use'] = None
            df_path['Clutter_Height'] = 0.0
        else:
            df_path = get_land_use(
                _worker_nlcd_file, df_pe, nlcd_data_cache=_worker_nlcd_cache
            )
            df_path = clutter_to_height(Clutter_height_lookup, df_path)

        _path_end_km = df_path['Distance_KM'].max()
        df_path.loc[
            df_path['Distance_KM'] > _path_end_km - _CLUTTER_CLEAR_END_KM,
            'Clutter_Height',
        ] = 0.0

        d = df_path['Distance_KM'].to_numpy(dtype='d')
        h = df_path['Elevation'].to_numpy(dtype='d')
        R = df_path['Clutter_Height'].to_numpy(dtype='d')
        zone = np.full(len(df_path), climatic_zone, dtype='d')

        _lb, Ep = P1812.bt_loss(
            f, p, d, h, R, zone, htg, rcv_ant_hgt, pol,
            start_point[1], lat, start_point[0], lon,
            pL=pL, sigmaL=sigmaL, Ptx=Ptx,
        )

        _az_coords = list(zip(df_pe['Latitude_DD'], df_pe['Longitude_DD']))
        _az_elevations = df_pe['Elevation'].tolist()
        _az_elevations[0] += htg
        _az_elevations[-1] += rcv_ant_hgt
        az_el = analyze_rf_profile(_az_coords, _az_elevations)

        if az_el['is_obstructed']:
            pattern_az = az_el['first_obstruction_azimuth_deg']
            pattern_el = az_el['first_obstruction_elevation_angle_deg']
        else:
            pattern_az = az_el['end_azimuth_deg']
            pattern_el = az_el['end_elevation_angle_deg']

        rel_field = get_tilted_field_cubic(
            pattern_az, pattern_el, ant_tilt_heading, ant_tilt,
            verbose=False, az_data=_worker_az_data, el_data=_worker_el_data,
        )

        combined = rel_field['combined']
        pattern_loss_db = (
            20.0 * math.log10(combined) if combined > 0.0 else float('-inf')
        )
        Ep_with_pattern = Ep + pattern_loss_db
        recv_elev = round(float(df_pe['Elevation'].iloc[-1]), 1)

        return (
            idx,
            round(Ep, 2), round(Ep_with_pattern, 2), round(pattern_el, 3),
            recv_elev,
            None,
        )

    except (FileNotFoundError, ValueError) as exc:
        return idx, None, None, None, None, str(exc)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    # All GUI dialogs (folder picker + receive locations) share one Tk() root
    # to avoid issues with multiple Tk instances on Linux.
    if '--no-select' not in sys.argv:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog

        _tk_root = tk.Tk()
        _tk_root.withdraw()
        _tk_root.attributes('-topmost', True)

        # Folder picker: always shown so the user can confirm or change the
        # study folder before a potentially long run.
        # If the user navigates into a subfolder (e.g. input/), walk up to
        # find the nearest ancestor that contains transmitter.conf.
        _picker_initial = str(study_folder)
        while True:
            _selected = filedialog.askdirectory(
                title='Select study folder',
                initialdir=_picker_initial,
                parent=_tk_root,
            )

            if not _selected:
                _tk_root.destroy()
                print('No folder selected. Exiting.')
                sys.exit(0)

            # Walk up from selected path to find transmitter.conf (max 3 levels).
            _candidate = Path(_selected)
            _found = None
            for _ in range(3):
                if (_candidate / 'transmitter.conf').exists():
                    _found = _candidate
                    break
                _candidate = _candidate.parent
            if _found is None:
                _tk_root.lift()
                _tk_root.focus_force()
                messagebox.showerror(
                    'No transmitter.conf',
                    'Directory does not have a transmitter.conf file.\n\n'
                    'Open a study directory containing a transmitter.conf'
                    ' file.',
                    parent=_tk_root,
                )
                _picker_initial = str(Path(_selected).parent)
                continue

            if _found != Path(str(study_folder).rstrip('/')):
                # Save new folder to file_paths.conf
                _fp_conf_path = (
                    Path(__file__).parent.parent / 'file_paths.conf'
                )
                _fp_lines = _fp_conf_path.read_text().splitlines()
                _fp_conf_path.write_text(
                    '\n'.join(
                        (
                            line.split('=')[0] + '= '
                            + str(_found).rstrip('/') + '/'
                            if line.strip().startswith('study_folder')
                            else line
                        )
                        for line in _fp_lines
                    ) + '\n'
                )
                # Reload transmitter config in-place — no restart needed
                study_folder = _found
                _cfg.read(study_folder / 'transmitter.conf')
                _transmitter_conf_ok = 'transmitter' in _cfg
                if _transmitter_conf_ok:
                    _sl = _cfg['transmitter']['site_lon_lat'].split(',')
                    start_point = (float(_sl[0]), float(_sl[1]))
                    interval = int(
                        _cfg['transmitter'].get('path_interval_m', 100)
                    )
                    climatic_zone = int(
                        _cfg['transmitter'].get('climatic_zone', 4)
                    )
                    f = float(_cfg['transmitter']['frequency_ghz'])
                    htg = float(
                        _cfg['transmitter']['antenna_height_agl_m']
                    )
                    pol = int(_cfg['transmitter'].get('polarisation', 1))
                    pL = float(
                        _cfg['transmitter'].get('location_percentage', 50)
                    )
                    sigmaL = float(
                        _cfg['transmitter'].get(
                            'location_variability_db', 5.5
                        )
                    )
                    Ptx = float(_cfg['transmitter']['erp_kw'])
                    ant_tilt_heading = float(
                        _cfg['transmitter']['antenna_tilt_heading_deg']
                    )
                    ant_tilt = float(
                        _cfg['transmitter']['antenna_tilt_down_deg']
                    )
                    p = float(
                        _cfg['transmitter'].get('time_percentage', 50)
                    )
                    no_clutter = (
                        _cfg['transmitter']
                        .get('run_without_clutter', 'no')
                        .strip().lower() == 'yes'
                    )
                    output_gpkg = (
                        _cfg['transmitter']
                        .get('output_gpkg', 'no')
                        .strip().lower() == 'yes'
                    )
                print(f'Study folder: {study_folder.name}')
            break

    # Avoid circular import at module level
    try:
        from P1812CovCalc.az_el_to_rx import analyze_rf_profile
    except ImportError:
        from az_el_to_rx import analyze_rf_profile

    try:
        from P1812CovCalc.tilted_antenna import get_tilted_field_cubic, load_pattern_csv
    except ImportError:
        from tilted_antenna import get_tilted_field_cubic, load_pattern_csv

    study_folder.mkdir(parents=True, exist_ok=True)
    _input_dir = study_folder / 'input'
    _output_dir = study_folder / 'output'
    _input_dir.mkdir(exist_ok=True)
    _output_dir.mkdir(exist_ok=True)

    _RX_REQUIRED = {'site_name', 'extra_info', 'longitude', 'latitude', 'rcv_ant_hgt'}

    def _validate_rx_csv(path):
        """Return True if path is a CSV with the required receive-location headers."""
        try:
            with open(path, newline='') as _fv:
                _hdrs = csv.DictReader(_fv).fieldnames or []
            return _RX_REQUIRED.issubset(set(_hdrs))
        except OSError:
            return False

    # Input file dialog — always shown so the user can confirm or change
    # the receive locations file before each run.
    if '--no-select' not in sys.argv:
        try:
            from P1812CovCalc.generate_receive_locations import (
                DEFAULT_RADIUS_KM as _DEF_R,
            )
            from P1812CovCalc.generate_receive_locations import (
                DEFAULT_SPACING_M as _DEF_S,
            )
            from P1812CovCalc.generate_receive_locations import (
                write_receive_locations,
            )
        except ImportError:
            from generate_receive_locations import (
                DEFAULT_RADIUS_KM as _DEF_R,
            )
            from generate_receive_locations import (
                DEFAULT_SPACING_M as _DEF_S,
            )
            from generate_receive_locations import (
                write_receive_locations,
            )

        # _tk_root was created by the folder picker block above and is reused here.

        def _show_settings():
            """Edit run_without_clutter and path_interval_m in transmitter.conf."""
            _conf_path = study_folder / 'transmitter.conf'
            _orig_clutter = (
                _cfg['transmitter'].get('run_without_clutter', 'no').strip()
            )
            _orig_interval = (
                _cfg['transmitter'].get('path_interval_m', '100').strip()
            )

            _sdlg = tk.Toplevel(_tk_root)
            _sdlg.title('Settings')
            _sdlg.attributes('-topmost', True)
            _sdlg.resizable(False, False)

            _clutter_var = tk.BooleanVar(value=_orig_clutter.lower() == 'yes')
            _interval_var = tk.StringVar(value=_orig_interval)
            _pad = {'padx': 12, 'pady': 5}

            tk.Checkbutton(
                _sdlg, text='Run without clutter', variable=_clutter_var,
            ).grid(row=0, column=0, columnspan=2, sticky='w', **_pad)

            tk.Label(
                _sdlg, text='Path profile sampling interval (m):',
            ).grid(row=1, column=0, sticky='e', **_pad)
            tk.Entry(
                _sdlg, textvariable=_interval_var, width=8,
            ).grid(row=1, column=1, sticky='w', **_pad)

            def _save():
                global no_clutter, interval
                _new_iv = _interval_var.get().strip()
                try:
                    _int_val = int(_new_iv)
                    if _int_val <= 0:
                        raise ValueError
                except ValueError:
                    messagebox.showerror(
                        'Invalid value',
                        'Sampling interval must be a positive integer.',
                        parent=_sdlg,
                    )
                    return
                _new_clutter = 'yes' if _clutter_var.get() else 'no'
                _lines = _conf_path.read_text().splitlines()
                _out_lines = []
                _clutter_found = _interval_found = False
                for _ln in _lines:
                    _s = _ln.strip()
                    if _s.startswith('run_without_clutter') and '=' in _s:
                        _out_lines.append(
                            f'run_without_clutter = {_new_clutter}'
                        )
                        _clutter_found = True
                    elif _s.startswith('path_interval_m') and '=' in _s:
                        _out_lines.append(f'path_interval_m = {_new_iv}')
                        _interval_found = True
                    else:
                        _out_lines.append(_ln)
                if not _clutter_found:
                    _out_lines.append(
                        f'run_without_clutter = {_new_clutter}'
                    )
                if not _interval_found:
                    _out_lines.append(f'path_interval_m = {_new_iv}')
                _conf_path.write_text('\n'.join(_out_lines) + '\n')
                _cfg.read(_conf_path)
                no_clutter = _new_clutter == 'yes'
                interval = _int_val
                _sdlg.destroy()

            def _cancel():
                _sdlg.destroy()

            _sbf = tk.Frame(_sdlg)
            _sbf.grid(row=2, column=0, columnspan=2, pady=(4, 12))
            tk.Button(_sbf, text='Save', width=8, command=_save).pack(
                side=tk.LEFT, padx=6,
            )
            tk.Button(_sbf, text='Cancel', width=8, command=_cancel).pack(
                side=tk.LEFT, padx=6,
            )

            _sdlg.transient(_tk_root)
            _sdlg.grab_set()
            _sdlg.after(50, _sdlg.lift)
            _sdlg.after(50, _sdlg.focus_force)
            _tk_root.wait_window(_sdlg)

        # Three-button dialog — reuse _tk_root directly (deiconify) so the
        # window manager treats it as a primary window and shows it reliably.
        _rx_choice = [None]
        _done_var = tk.BooleanVar(_tk_root, value=False)

        for _w in _tk_root.winfo_children():
            _w.destroy()
        _tk_root.title('Receive locations')
        _tk_root.attributes('-topmost', True)
        _tk_root.resizable(False, False)
        _tk_root.deiconify()
        _tk_root.lift()
        _tk_root.focus_force()

        tk.Label(
            _tk_root,
            text='Select receive locations file:',
        ).grid(row=0, column=0, columnspan=3, padx=16, pady=(14, 10))

        def _do_load():
            _rx_choice[0] = 'load'
            _done_var.set(True)

        def _do_generate():
            _rx_choice[0] = 'generate'
            _done_var.set(True)

        def _on_close():
            _done_var.set(True)

        _mbf = tk.Frame(_tk_root)
        _mbf.grid(row=1, column=0, columnspan=3, padx=16, pady=(0, 14))
        tk.Button(
            _mbf, text='Load existing CSV', width=16, command=_do_load,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            _mbf, text='Generate new', width=14, command=_do_generate,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            _mbf, text='Settings', width=10, command=_show_settings,
        ).pack(side=tk.LEFT, padx=4)

        _tk_root.protocol('WM_DELETE_WINDOW', _on_close)
        _tk_root.wait_variable(_done_var)
        _tk_root.withdraw()

        if _rx_choice[0] is None:
            _tk_root.destroy()
            print('Cancelled. Exiting.')
            sys.exit(0)

        _load = (_rx_choice[0] == 'load')
        _rx_gen_spacing = None  # set below only when a new file is generated

        if _load:
            while True:
                _picked = filedialog.askopenfilename(
                    title='Select receive locations CSV',
                    initialdir=str(_input_dir),
                    filetypes=[('CSV files', '*.csv'), ('All files', '*.*')],
                    parent=_tk_root,
                )
                if not _picked:
                    _tk_root.destroy()
                    print('No file selected. Exiting.')
                    sys.exit(0)
                if _validate_rx_csv(_picked):
                    rx_file = Path(_picked)
                    break
                messagebox.showerror(
                    'Invalid file',
                    f'The selected file is missing required columns:\n'
                    f'{", ".join(sorted(_RX_REQUIRED))}\n\nPlease choose another file.',
                    parent=_tk_root,
                )
        else:
            _fname_in = simpledialog.askstring(
                'Output filename',
                'Filename for the new receive locations CSV\n(saved in the input folder):',
                initialvalue='receive_locations.csv',
                parent=_tk_root,
            )
            if not _fname_in:
                _tk_root.destroy()
                print('Cancelled. Exiting.')
                sys.exit(0)
            _fname = _fname_in.strip()
            if not _fname.lower().endswith('.csv'):
                _fname += '.csv'

            while True:
                _r_in = simpledialog.askstring(
                    'Study radius',
                    f'Study radius in km (default {_DEF_R}):',
                    initialvalue=str(_DEF_R),
                    parent=_tk_root,
                )
                if _r_in is None:
                    _tk_root.destroy()
                    print('Cancelled. Exiting.')
                    sys.exit(0)
                _s_in = simpledialog.askstring(
                    'Point spacing',
                    f'Point spacing in meters (default {_DEF_S}):',
                    initialvalue=str(_DEF_S),
                    parent=_tk_root,
                )
                if _s_in is None:
                    _tk_root.destroy()
                    print('Cancelled. Exiting.')
                    sys.exit(0)
                try:
                    _radius = float(_r_in) if _r_in.strip() else float(_DEF_R)
                    _spacing = float(_s_in) if _s_in.strip() else float(_DEF_S)
                except ValueError:
                    messagebox.showerror(
                        'Invalid input', 'Please enter numeric values.',
                        parent=_tk_root,
                    )
                    continue
                _n_est = int(math.pi * (_radius * 1000 / _spacing) ** 2)
                if _n_est > 100_000 and messagebox.askyesno(
                    'Large study',
                    f'Estimated {_n_est:,} locations — this may take a long time.\n\n'
                    'Revise radius or spacing?',
                    parent=_tk_root,
                ):
                    continue
                break

            rx_file = _input_dir / _fname
            write_receive_locations(
                point_spacing=_spacing,
                study_radius_km=_radius,
                output_path=rx_file,
            )
            _rx_gen_spacing = _spacing

        _tk_root.destroy()
    else:
        # --no-select: fall back to receive_locations.csv
        rx_file = _input_dir / 'receive_locations.csv'
        _rx_gen_spacing = None
        if not rx_file.exists():
            print(f'No receive_locations.csv found in {_input_dir}. Exiting.')
            sys.exit(1)

    # Output file name is derived from the input file name: <stem>_out.csv
    study_file = _output_dir / (rx_file.stem + '_out.csv')

    print(f'Receive locations file: {rx_file.name}', flush=True)

    df_rx = pd.read_csv(rx_file)
    _study_existed = study_file.exists()
    _needs_rebuild = not _study_existed
    if not _needs_rebuild:
        _df_ex = pd.read_csv(study_file)
        _result_cols = {
            'field_strength_dBuV_m',
            'field_strength_with_pattern_dBuV_m',
            'pattern_elevation_deg',
            'receive_elevation_m',
        }
        _input_cols = [c for c in df_rx.columns if c not in _result_cols]
        _ex_input_cols = [c for c in _input_cols if c in _df_ex.columns]
        _needs_rebuild = (
            len(_df_ex) != len(df_rx)
            or not df_rx[_input_cols].reset_index(drop=True).equals(
                _df_ex[_ex_input_cols].reset_index(drop=True)
            )
        )
    _archive_n = None  # version number used when archiving study_locations.csv
    if _needs_rebuild:
        print('Calculating paths', flush=True)
        if _study_existed:
            _archive_n = 1
            while True:
                _archive = study_file.with_name(
                    f'{study_file.stem}_{_archive_n}{study_file.suffix}'
                )
                if not _archive.exists():
                    break
                _archive_n += 1
            study_file.rename(_archive)
            print(f'Renamed {study_file.name} to {_archive.name}')
        for col in (
            'field_strength_dBuV_m',
            'field_strength_with_pattern_dBuV_m',
            'pattern_elevation_deg',
            'receive_elevation_m',
        ):
            if col not in df_rx.columns:
                df_rx[col] = ''
        df_rx.to_csv(study_file, index=False)
        print(f'Created {study_file.name} from {rx_file.name}')
    df_study = pd.read_csv(study_file)
    verbose = len(df_study) == 1

    # Pre-load antenna pattern CSVs once; reused on every location iteration.
    _az_data = load_pattern_csv(_cfg['paths']['azimuth_pattern'], verbose=verbose)
    _el_data = load_pattern_csv(_cfg['paths']['elevation_pattern'], verbose=verbose)

    _missing_tiles: list = []

    # Scan every location once to collect the unique DEM tile sets needed.
    # This drives both the NLCD tile-cache build and the DEM pre-load.
    _scan_tile_combos: set = set()
    _scan_dem_paths: set = set()
    for _loc_row in df_study.itertuples(index=False):
        _end_pt = (float(_loc_row.longitude), float(_loc_row.latitude))
        try:
            _tiles = find_tif_tiles(tif_dir, start_point, _end_pt)
            _scan_tile_combos.add(tuple(sorted(str(p) for p in _tiles)))
            _scan_dem_paths.update(_tiles)
        except FileNotFoundError:
            pass  # reported per-location later

    # Build NLCD tile-keyed caches (persistent, reused across studies).
    if no_clutter:
        _study_nlcd_file = None
        print('Clutter disabled — NLCD data will not be loaded.')
    else:
        _study_nlcd_file = get_study_nlcd_from_tile_caches(
            LU_file, list(_scan_dem_paths), verbose=True,
        )

    # Pre-load all DEM raster data in the main process so workers receive
    # tile arrays via pickle rather than re-reading from disk independently.
    _preloaded_tif_cache: dict = {}
    if _scan_tile_combos:
        print(
            f'Pre-loading {len(_scan_tile_combos)} DEM tile set(s) ...',
            flush=True,
        )
        for _combo in _scan_tile_combos:
            _combo_paths = list(_combo)
            if len(_combo_paths) == 1:
                with rasterio.open(_combo_paths[0]) as _src:
                    _preloaded_tif_cache[_combo] = (
                        _src.read(1), _src.crs, _src.transform,
                        _src.height, _src.width,
                    )
            else:
                _dss = [rasterio.open(p) for p in _combo_paths]
                try:
                    _mrg, _tfm = rasterio_merge(_dss)
                    _preloaded_tif_cache[_combo] = (
                        _mrg[0], _dss[0].crs, _tfm,
                        _mrg[0].shape[0], _mrg[0].shape[1],
                    )
                finally:
                    for _ds in _dss:
                        _ds.close()

    if verbose:
        # Single-location: sequential with full verbose output
        _tif_cache: dict = _preloaded_tif_cache
        _nlcd_data_cache: dict = {}

        for idx, _loc in df_study.iterrows():
            end_point = (float(_loc['longitude']), float(_loc['latitude']))
            hrg = float(_loc['rcv_ant_hgt'])

            try:
                tif_files = find_tif_tiles(tif_dir, start_point, end_point)
                df_path_elevations = extract_elevation_along_path(
                    tif_files, start_point, end_point, interval,
                    verbose=False, tif_cache=_tif_cache,
                )

                # -------------   Land use data  ----------------

                Longitude_points = df_path_elevations['Longitude_DD'].to_list()
                Latitude_points = df_path_elevations['Latitude_DD'].to_list()
                area_dim = (
                    min(Longitude_points), min(Latitude_points),
                    max(Longitude_points), max(Latitude_points),
                )
                bounds = (
                    math.floor(min(Longitude_points)), math.floor(min(Latitude_points)),
                    math.ceil(max(Longitude_points)), math.ceil(max(Latitude_points)),
                )

                ### Change to pandas.dataframe
                coords = []
                for i in range(len(Latitude_points)):
                    coordinates = (Longitude_points[i], Latitude_points[i])
                    coords.append(coordinates)

                if no_clutter:
                    df_path = df_path_elevations.copy()
                    df_path['Land_Use'] = None
                    df_path['Clutter_Height'] = 0.0
                else:
                    df_path = get_land_use(
                        _study_nlcd_file, df_path_elevations,
                        nlcd_data_cache=_nlcd_data_cache,
                    )
                    df_path = clutter_to_height(Clutter_height_lookup, df_path)

                _path_end_km = df_path['Distance_KM'].max()
                df_path.loc[
                    df_path['Distance_KM'] > _path_end_km - _CLUTTER_CLEAR_END_KM,
                    'Clutter_Height',
                ] = 0.0

                # Calculate path loss and field strength
                lam_t = start_point[0]  # Transmitter longitude (deg)
                phi_t = start_point[1]  # Transmitter latitude (deg)
                lam_r = end_point[0]    # Receiver longitude (deg)
                phi_r = end_point[1]    # Receiver latitude (deg)

                d = df_path['Distance_KM'].to_numpy(dtype='d')
                h = df_path['Elevation'].to_numpy(dtype='d')
                R = df_path['Clutter_Height'].to_numpy(dtype='d')
                # Radio-climatic zone (1 - Sea, 3 - Coastal land, 4 - Inland)
                zone = np.full(len(df_path), climatic_zone, dtype='d')

                Lb, Ep = P1812.bt_loss(
                    f, p, d, h, R, zone, htg, hrg, pol, phi_t, phi_r,
                    lam_t, lam_r, pL=pL, sigmaL=sigmaL, Ptx=Ptx,
                )

                _az_coords = list(zip(
                    df_path_elevations['Latitude_DD'],
                    df_path_elevations['Longitude_DD'],
                ))
                _az_elevations = df_path_elevations['Elevation'].tolist()
                _az_elevations[0] += htg
                _az_elevations[-1] += hrg
                az_el = analyze_rf_profile(_az_coords, _az_elevations)

                # Use first obstruction angles for pattern lookup when path is blocked;
                # the signal diffracts at the obstacle so the incident direction matters.
                if az_el['is_obstructed']:
                    pattern_az = az_el['first_obstruction_azimuth_deg']
                    pattern_el = az_el['first_obstruction_elevation_angle_deg']
                    pattern_target = 'first obstruction'
                else:
                    pattern_az = az_el['end_azimuth_deg']
                    pattern_el = az_el['end_elevation_angle_deg']
                    pattern_target = 'receive site'

                rel_field = get_tilted_field_cubic(
                    pattern_az, pattern_el, ant_tilt_heading, ant_tilt,
                    verbose=True, az_data=_az_data, el_data=_el_data,
                )

                combined = rel_field['combined']
                pattern_loss_db = (
                    20.0 * math.log10(combined) if combined > 0.0 else float('-inf')
                )
                Ep_with_pattern = Ep + pattern_loss_db


                df_study.at[idx, 'field_strength_dBuV_m'] = round(Ep, 2)
                df_study.at[idx, 'field_strength_with_pattern_dBuV_m'] = round(Ep_with_pattern, 2)
                df_study.at[idx, 'pattern_elevation_deg'] = round(pattern_el, 3)
                df_study.at[idx, 'receive_elevation_m'] = round(
                    float(df_path_elevations['Elevation'].iloc[-1]), 1
                )

            except (FileNotFoundError, ValueError) as exc:
                _missing_tiles.append(str(exc))
                print(f'  Skipping location {idx}: {exc}')

    else:
        # Multi-location: parallel processing via ProcessPoolExecutor.
        n_workers = min(len(df_study), os.cpu_count() or 1)
        _task_args = [
            (idx, float(row['longitude']), float(row['latitude']),
             float(row['rcv_ant_hgt']))
            for idx, row in df_study.iterrows()
        ]
        _chunk_size = max(1, len(_task_args) // (n_workers * 4))

        _total_locs = len(_task_args)
        _show_progress = _total_locs > 5000
        _is_tty = _show_progress and sys.stdout.isatty()
        # TTY: refresh every ~1%; non-TTY: print every ~10%
        _report_every = max(1, _total_locs // (100 if _is_tty else 10))
        _done_count = 0
        _t_start = time.monotonic()

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init,
            initargs=(_az_data, _el_data, _study_nlcd_file, _preloaded_tif_cache),
        ) as executor:
            for idx, fs_raw, fs, el, recv_elev, missing in executor.map(
                _compute_location, _task_args, chunksize=_chunk_size
            ):
                _done_count += 1
                if missing is not None:
                    _missing_tiles.append(missing)
                    if not _show_progress:
                        print(f'  Skipping location {idx}: {missing}')
                    continue
                df_study.at[idx, 'field_strength_dBuV_m'] = fs_raw
                df_study.at[idx, 'field_strength_with_pattern_dBuV_m'] = fs
                df_study.at[idx, 'pattern_elevation_deg'] = el
                df_study.at[idx, 'receive_elevation_m'] = recv_elev
                if _show_progress and (
                    _done_count % _report_every == 0 or _done_count == _total_locs
                ):
                    _elapsed = time.monotonic() - _t_start
                    _remaining = _elapsed * (_total_locs - _done_count) / _done_count
                    _m, _s = divmod(int(_remaining), 60)
                    _pct = 100.0 * _done_count / _total_locs
                    _line = (
                        f'  {_pct:5.1f}%  '
                        f'({_done_count:,}/{_total_locs:,})  '
                        f'~{_m}m {_s:02d}s remaining'
                    )
                    if _is_tty:
                        print(f'\r{_line}   ', end='', flush=True)
                    else:
                        print(_line, flush=True)

        if _is_tty:
            print()  # move past the \r progress line

    if _missing_tiles:
        _skip_idx = df_study[
            df_study['field_strength_with_pattern_dBuV_m'].eq('')
            | df_study['field_strength_with_pattern_dBuV_m'].isna()
        ].index
        df_study = df_study.drop(index=_skip_idx).reset_index(drop=True)

    df_study.to_csv(study_file, index=False)
    print(f'\nResults written to {study_file.name}')

    if output_gpkg:
        try:
            import geopandas as gpd
            from shapely.geometry import Point

            _gpkg_file = study_file.with_suffix('.gpkg')
            if _gpkg_file.exists() and _archive_n is not None:
                _gpkg_archive = _gpkg_file.with_name(
                    f'{_gpkg_file.stem}_{_archive_n}{_gpkg_file.suffix}'
                )
                _gpkg_file.rename(_gpkg_archive)
                print(f'Renamed {_gpkg_file.name} to {_gpkg_archive.name}')

            _gdf_tx = gpd.GeoDataFrame(
                {
                    'label': [study_folder.name],
                    'site_lon_lat': [_cfg['transmitter']['site_lon_lat']],
                    'frequency_ghz': [f],
                    'erp_kw': [Ptx],
                    'antenna_height_agl_m': [htg],
                },
                geometry=[Point(start_point[0], start_point[1])],
                crs='EPSG:4326',
            )
            _gdf_tx.to_file(_gpkg_file, layer='transmitter', driver='GPKG')

            _gdf_study = gpd.GeoDataFrame(
                df_study,
                geometry=gpd.points_from_xy(
                    df_study['longitude'], df_study['latitude']
                ),
                crs='EPSG:4326',
            )
            _gdf_study.to_file(_gpkg_file, layer='study_locations', driver='GPKG')

            print(f'GeoPackage written to {_gpkg_file.name}')
        except ImportError:
            print('geopandas not installed — skipping GeoPackage output.')

    # Write a settings summary text file alongside the output files,
    # archiving any existing one with the same version number as the csv/gpkg.
    _txt_file = study_file.with_suffix('.txt')
    if _txt_file.exists() and _archive_n is not None:
        _txt_archive = _txt_file.with_name(
            f'{_txt_file.stem}_{_archive_n}{_txt_file.suffix}'
        )
        _txt_file.rename(_txt_archive)
        print(f'Renamed {_txt_file.name} to {_txt_archive.name}')
    _gpkg_name = study_file.with_suffix('.gpkg').name if output_gpkg else 'n/a'
    _az_pat = _cfg['paths'].get('azimuth_pattern', 'n/a')
    _el_pat = _cfg['paths'].get('elevation_pattern', 'n/a')
    _run_dt = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    _txt_lines = [
        'P1812CovCalc Study Settings',
        f'Run date/time : {_run_dt}',
        '',
        '[File Paths]',
        f'study_folder          = {study_folder}',
        f'tif_dir               = {tif_dir}',
        f'lu_file               = {LU_file}',
        f'clutter_height_lookup = {Clutter_height_lookup}',
        f'azimuth_pattern       = {_az_pat}',
        f'elevation_pattern     = {_el_pat}',
        '',
        '[Study Files]',
        f'input_file  = {rx_file.name}',
        f'output_csv  = {study_file.name}',
        f'output_gpkg = {_gpkg_name}',
        *(
            [f'point_spacing_m = {_rx_gen_spacing:g}']
            if _rx_gen_spacing is not None
            else []
        ),
        '',
        '[Transmitter]',
        f'site_lon_lat              = {_cfg["transmitter"]["site_lon_lat"]}',
        f'frequency_ghz             = {f}',
        f'erp_kw                    = {Ptx}',
        f'antenna_height_agl_m      = {htg}',
        f'antenna_tilt_heading_deg  = {ant_tilt_heading}',
        f'antenna_tilt_down_deg     = {ant_tilt}',
        f'polarisation              = {pol}',
        '',
        '[Run Parameters]',
        f'path_interval_m        = {interval}',
        f'climatic_zone          = {climatic_zone}',
        f'time_percentage        = {p}',
        f'location_percentage    = {pL}',
        f'location_variability_db= {sigmaL}',
        f'run_without_clutter    = {"yes" if no_clutter else "no"}',
        f'output_gpkg            = {"yes" if output_gpkg else "no"}',
    ]
    _txt_file.write_text('\n'.join(_txt_lines) + '\n')
    print(f'Settings written to {_txt_file.name}')

    if _missing_tiles:
        _unique_missing = sorted(set(_missing_tiles))
        print(f'\nSkipped {len(_skip_idx)} location(s) — missing DEM tiles:')
        for _msg in _unique_missing:
            print(f'  {_msg}')


