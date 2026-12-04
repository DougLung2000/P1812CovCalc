import configparser
import csv
import glob
import math
import os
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

def get_or_create_nlcd_cache(lu_source, start_lonlat, end_lonlat, verbose=True):
    """Return a cached NLCD crop covering the path, creating it if needed.

    The cache filename encodes the path bounding box rounded to 0.01 degrees
    so each unique path area gets its own file and no two paths share a crop
    that doesn't cover both of them.
    """
    lons = [start_lonlat[0], end_lonlat[0]]
    lats = [start_lonlat[1], end_lonlat[1]]

    xmin = round(min(lons) - 0.01, 2)
    ymin = round(min(lats) - 0.01, 2)
    xmax = round(max(lons) + 0.01, 2)
    ymax = round(max(lats) + 0.01, 2)

    # Encode bbox in filename; replace '-' with 'n' and '.' with 'p'
    def _fmt(v):
        sign = 'n' if v < 0 else 'p'
        return sign + f'{abs(v):.2f}'.replace('.', 'd')

    cache_name = (
        f'LC_{_fmt(xmin)}_{_fmt(xmax)}_{_fmt(ymin)}_{_fmt(ymax)}.tif'
    )

    cache_dir = Path(lu_source).parent / 'cache'
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / cache_name

    if cache_file.exists():
        if verbose:
            print(f'Using cached NLCD: {cache_file.name}')
        return cache_file

    if verbose:
        print(f'Creating NLCD cache: {cache_file.name}')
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


def _worker_init(az_data, el_data, nlcd_file):
    """Called once per worker process to initialise per-process caches."""
    global _worker_az_data, _worker_el_data
    global _worker_tif_cache, _worker_nlcd_cache, _worker_nlcd_file
    _worker_az_data = az_data
    _worker_el_data = el_data
    _worker_tif_cache = {}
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
    # Folder picker: always shown at startup so the user can confirm or change
    # the study folder before a potentially long run.  Pass --no-select to skip
    # (useful for headless / scripted runs).
    if '--no-select' not in sys.argv:
        import tkinter as tk
        from tkinter import filedialog

        _picker_initial = str(study_folder)
        _picker_title = 'Select study folder'
        while True:
            _tk_root = tk.Tk()
            _tk_root.withdraw()
            _tk_root.attributes('-topmost', True)
            _new_folder = filedialog.askdirectory(
                title=_picker_title,
                initialdir=_picker_initial,
            )
            _tk_root.destroy()

            if not _new_folder:
                print('No folder selected. Exiting.')
                sys.exit(0)

            # Restart if a different folder was chosen so module-level config reloads.
            _new_folder_path = Path(_new_folder.rstrip('/') + '/')
            if _new_folder_path != Path(str(study_folder).rstrip('/') + '/'):
                _fp_conf_path = Path(__file__).parent.parent / 'file_paths.conf'
                _fp_lines = _fp_conf_path.read_text().splitlines()
                _fp_conf_path.write_text(
                    '\n'.join(
                        (
                            line.split('=')[0] + '= ' + _new_folder.rstrip('/') + '/'
                            if line.strip().startswith('study_folder')
                            else line
                        )
                        for line in _fp_lines
                    ) + '\n'
                )
                print(f'Study folder set to: {_new_folder}')
                os.execv(sys.executable, [sys.executable] + sys.argv)

            # Same folder selected: check transmitter.conf is present
            if not _transmitter_conf_ok:
                print(
                    f'No transmitter.conf found in {study_folder}\n'
                    'Please select a valid study folder.'
                )
                _picker_title = 'No transmitter.conf — select a valid study folder'
                _picker_initial = str(study_folder.parent)
                continue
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

        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog

        _rx_default = _input_dir / 'receive_locations.csv'
        _dlg_root = tk.Tk()
        _dlg_root.withdraw()
        _dlg_root.attributes('-topmost', True)

        _load = messagebox.askyesno(
            'Select receive locations',
            'Select receive locations file:\n\n'
            'Yes = load an existing CSV file\n'
            'No  = generate a new one',
            parent=_dlg_root,
        )

        if _load:
            while True:
                _picked = filedialog.askopenfilename(
                    title='Select receive locations CSV',
                    initialdir=str(_input_dir),
                    filetypes=[('CSV files', '*.csv'), ('All files', '*.*')],
                    parent=_dlg_root,
                )
                if not _picked:
                    _dlg_root.destroy()
                    print('No file selected. Exiting.')
                    sys.exit(0)
                if _validate_rx_csv(_picked):
                    rx_file = Path(_picked)
                    print(f'Using {rx_file.name}')
                    break
                messagebox.showerror(
                    'Invalid file',
                    f'The selected file is missing required columns:\n'
                    f'{", ".join(sorted(_RX_REQUIRED))}\n\nPlease choose another file.',
                    parent=_dlg_root,
                )
        else:
            _fname_in = simpledialog.askstring(
                'Output filename',
                'Filename for the new receive locations CSV\n(saved in the input folder):',
                initialvalue='receive_locations.csv',
                parent=_dlg_root,
            )
            if not _fname_in:
                _dlg_root.destroy()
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
                    parent=_dlg_root,
                )
                if _r_in is None:
                    _dlg_root.destroy()
                    print('Cancelled. Exiting.')
                    sys.exit(0)
                _s_in = simpledialog.askstring(
                    'Point spacing',
                    f'Point spacing in meters (default {_DEF_S}):',
                    initialvalue=str(_DEF_S),
                    parent=_dlg_root,
                )
                if _s_in is None:
                    _dlg_root.destroy()
                    print('Cancelled. Exiting.')
                    sys.exit(0)
                try:
                    _radius = float(_r_in) if _r_in.strip() else float(_DEF_R)
                    _spacing = float(_s_in) if _s_in.strip() else float(_DEF_S)
                except ValueError:
                    messagebox.showerror(
                        'Invalid input', 'Please enter numeric values.',
                        parent=_dlg_root,
                    )
                    continue
                _n_est = int(math.pi * (_radius * 1000 / _spacing) ** 2)
                if _n_est > 100_000 and messagebox.askyesno(
                    'Large study',
                    f'Estimated {_n_est:,} locations — this may take a long time.\n\n'
                    'Revise radius or spacing?',
                    parent=_dlg_root,
                ):
                    continue
                break

            rx_file = _input_dir / _fname
            write_receive_locations(
                point_spacing=_spacing,
                study_radius_km=_radius,
                output_path=rx_file,
            )

        _dlg_root.destroy()
    else:
        # --no-select: fall back to receive_locations.csv
        rx_file = _input_dir / 'receive_locations.csv'
        if not rx_file.exists():
            print(f'No receive_locations.csv found in {_input_dir}. Exiting.')
            sys.exit(1)

    # Output file name is derived from the input file name: <stem>_out.csv
    study_file = _output_dir / (rx_file.stem + '_out.csv')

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

    # Build one NLCD cache covering the entire study before any per-path work.
    if no_clutter:
        _study_nlcd_file = None
        print('Clutter disabled — NLCD data will not be loaded.')
    else:
        _all_lons = df_study['longitude'].tolist() + [start_point[0]]
        _all_lats = df_study['latitude'].tolist() + [start_point[1]]
        _study_nlcd_file = get_or_create_nlcd_cache(
            LU_file,
            (min(_all_lons), min(_all_lats)),
            (max(_all_lons), max(_all_lats)),
            verbose=True,
        )

    if verbose:
        # Single-location: sequential with full verbose output
        _tif_cache: dict = {}
        _nlcd_data_cache: dict = {}

        for idx, _loc in df_study.iterrows():
            end_point = (float(_loc['longitude']), float(_loc['latitude']))
            hrg = float(_loc['rcv_ant_hgt'])

            try:
                tif_files = find_tif_tiles(tif_dir, start_point, end_point)
                df_path_elevations = extract_elevation_along_path(
                    tif_files, start_point, end_point, interval,
                    verbose=True, tif_cache=_tif_cache,
                )

                print(df_path_elevations.head(10))

                # -------------   Land use data  ----------------

                Longitude_points = df_path_elevations['Longitude_DD'].to_list()
                Latitude_points = df_path_elevations['Latitude_DD'].to_list()

                print("Longitude Points: ", len(Longitude_points))
                print("Latitude Points: ", len(Latitude_points))
                area_dim = (
                    min(Longitude_points), min(Latitude_points),
                    max(Longitude_points), max(Latitude_points),
                )
                print("Path boundaries: ", area_dim)
                bounds = (
                    math.floor(min(Longitude_points)), math.floor(min(Latitude_points)),
                    math.ceil(max(Longitude_points)), math.ceil(max(Latitude_points)),
                )
                print("Boundary box setting: ", bounds)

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

                print('Path from:', start_point, 'to', end_point)
                print(f'  Predicted path loss:          {Lb:.2f} dB')
                print(f'  Predicted field strength:     {Ep:.2f} dBuV/m')
                print(f'  Azimuth to receive site:      {az_el["end_azimuth_deg"]:.2f}°')
                print(f'  Elevation to receive site:    {az_el["end_elevation_angle_deg"]:.4f}°')
                print(f'  Pattern evaluated toward:     {pattern_target}')
                print(f'    Azimuth:  {pattern_az:.2f}°')
                print(f'    Elevation:{pattern_el:.4f}°')
                print(f'  Azimuth pattern field:        {rel_field["azimuth"]:.6f}')
                print(f'  Elevation pattern field:      {rel_field["elevation"]:.6f}')
                print(f'  Relative field strength:      {rel_field["combined"]:.6f}')
                print(f'  Field strength with pattern:  {Ep_with_pattern:.2f} dBuV/m')
                if not az_el['is_end_point_controlling']:
                    print('  Path obstructed:')
                    print(f'    First obstruction:  {az_el["first_obstruction_distance_km"]:.2f} km')
                    print(f'    Controlling point:  {az_el["controlling_distance_km"]:.4f} km')
                    print(f'    Controlling azimuth:{az_el["controlling_azimuth_deg"]:.2f}°')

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
            initargs=(_az_data, _el_data, _study_nlcd_file),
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
                if _show_progress:
                    if _done_count % _report_every == 0 or _done_count == _total_locs:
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
                else:
                    print(f'  Field strength with pattern:  {fs:.2f} dBuV/m')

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

    if _missing_tiles:
        _unique_missing = sorted(set(_missing_tiles))
        print(f'\nSkipped {len(_skip_idx)} location(s) — missing DEM tiles:')
        for _msg in _unique_missing:
            print(f'  {_msg}')


