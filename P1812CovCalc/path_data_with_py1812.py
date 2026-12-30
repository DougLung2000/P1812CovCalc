import csv
import datetime
import glob
import math
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.shutil as rasterio_shutil
from Py1812 import P1812
from pyproj import Geod, Transformer
from rasterio.crs import CRS  # noqa: F401
from rasterio.enums import Resampling
from rasterio.merge import merge as rasterio_merge
from rasterio.transform import from_bounds, rowcol
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.warp import transform as warp_transform

try:
    from P1812CovCalc._config import (
        find_config_path,
        nlcd_table_file,
        read_file_paths_conf,
    )
except ImportError:
    from _config import (
        find_config_path,
        nlcd_table_file,
        read_file_paths_conf,
    )

_cfg_path = find_config_path()
_cfg = read_file_paths_conf()

_paths = _cfg['paths'] if 'paths' in _cfg else {}  # noqa: SIM401
study_folder = Path(_paths.get('study_folder') or Path.home())
tif_dir = _paths.get('tif_dir', '')
LU_file = _paths.get('lu_file', '')
Clutter_height_lookup = (
    _paths.get('clutter_height_lookup') or
    str(nlcd_table_file('NLCD_Clutter_Heights_P1812.txt'))
)
Clutter_Loss_Lookup = (
    _paths.get('clutter_loss_lookup') or
    str(nlcd_table_file('NLCD_Clutter_Loss.csv'))
)

_transmitter_conf_ok = False
interval = 100
no_clutter = True
clutter_loss = False
output_gpkg = False
_cfg.read(study_folder / 'transmitter.conf')
_transmitter_conf_ok = 'transmitter' in _cfg
if _transmitter_conf_ok:
    _sl = _cfg['transmitter']['site_lon_lat'].split(',')
    start_point = (float(_sl[0]), float(_sl[1]))
    interval = int(_cfg['transmitter'].get('path_interval_m', 100))
    climatic_zone = int(_cfg['transmitter'].get('climatic_zone', 4))
    f = float(_cfg['transmitter']['frequency_ghz'])
    htg = float(_cfg['transmitter']['antenna_height_agl_m'])
    pol = int(_cfg['transmitter'].get('polarisation', 1))
    pL = float(_cfg['transmitter'].get('location_percentage', 50))
    sigmaL = float(
        _cfg['transmitter'].get('location_variability_db', 5.5)
    )
    Ptx = float(_cfg['transmitter']['erp_kw'])
    ant_tilt_heading = float(
        _cfg['transmitter']['antenna_tilt_heading_deg']
    )
    ant_tilt = float(_cfg['transmitter']['antenna_tilt_down_deg'])
    p = float(_cfg['transmitter'].get('time_percentage', 50))
    no_clutter = (
        _cfg['transmitter']
        .get('run_without_clutter', 'yes')
        .strip().lower() == 'yes'
    )
    clutter_loss = (
        _cfg['transmitter']
        .get('run_clutter_loss', 'no')
        .strip().lower() == 'yes'
    )
    output_gpkg = (
        _cfg['transmitter']
        .get('output_gpkg', 'no')
        .strip().lower() == 'yes'
    )

# Distance from path end to clear clutter (reduces edge-of-cell noise).
_CLUTTER_CLEAR_END_KM = 0.1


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
        for tile_lon in range(
            math.ceil(-max(lons)), math.ceil(-min(lons)) + 1
        ):
            pattern = str(
                tif_dir / f'USGS_1_n{tile_lat}w{tile_lon:03d}*.tif'
            )
            matches = glob.glob(pattern)
            if not matches:
                raise FileNotFoundError(
                    f'No USGS DEM tile found for n{tile_lat}w{tile_lon:03d}'
                    f' in {tif_dir}'
                )
            tiles.extend(sorted(matches))
    return tiles


def _next_version(output_dir):
    """Return the version number for the next re-applied study.

    Original results count as version 1.  Numbers are shared by all
    files in output_dir so that layer names stay unique.
    """
    versions = [1]
    for path in output_dir.iterdir():
        match = re.search(r'_v(\d+)$', path.stem)
        if match and path.suffix in ('.csv', '.gpkg', '.txt'):
            versions.append(int(match.group(1)))
    return max(versions) + 1


def _population_columns_last(df):
    """Return df with any census population columns moved to the end."""
    last = [c for c in ('population', 'households') if c in df.columns]
    return df[[c for c in df.columns if c not in last] + last]


def extract_elevation_along_path(
    tif_paths, start_lonlat, end_lonlat, interval_meters,
    verbose=True, tif_cache=None,
):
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
    path_coords = (
        geod.npts(lon1, lat1, lon2, lat2, npts=_npts) if _npts > 0 else []
    )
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
        print(
            f"DEM Image Dimensions: Height={tif_height}, Width={tif_width}"
        )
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
    that loads the same DEM tile regardless of study area or run date.
    """
    dem_stem = Path(dem_path).stem
    _m = re.search(r'(n\d+w\d+)', dem_stem, re.IGNORECASE)
    if _m is None:
        raise ValueError(
            f'Cannot parse DEM tile key (n{{N}}w{{W}}) from: {dem_stem}'
        )
    tile_key = _m.group(1).lower()

    cache_dir = Path(lu_source).parent / 'cache'
    cache_file = cache_dir / f'nlcd_{tile_key}.tif'

    if cache_file.exists():
        if verbose:
            print(f'Using NLCD tile cache: {cache_file.name}')
        return cache_file

    if not Path(lu_source).is_file():
        raise ValueError(f'NLCD file (lu_file) not found:\n{lu_source}')
    cache_dir.mkdir(exist_ok=True)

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
        dst_transform = from_bounds(
            xmin, ymin, xmax, ymax, dst_width, dst_height
        )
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


def check_lu_file(lu_source):
    """Raise ValueError unless lu_source names a GeoTIFF file."""
    if not lu_source:
        raise ValueError(
            'lu_file is not set in file_paths.conf.\n'
            'Set it to the NLCD land-cover .tif file.'
        )
    suffix = Path(lu_source).suffix.lower()
    if suffix == '.zip':
        raise ValueError(
            f'lu_file is a ZIP file:\n{lu_source}\n\n'
            'Extract it, then set lu_file in file_paths.conf to the .tif'
            ' file.'
        )
    if suffix not in ('.tif', '.tiff'):
        raise ValueError(f'lu_file must be a .tif file:\n{lu_source}')


def get_study_nlcd_from_tile_caches(lu_source, dem_tile_paths, verbose=True):
    """Return an NLCD raster covering all DEM tiles needed for a study.

    Builds one nlcd_n{N}w{W}.tif per unique DEM cell (reused across studies),
    then merges them into a combined cache when more than one cell is needed.
    The merged file is also cached and named after its constituent tile keys.
    """
    check_lu_file(lu_source)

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
        tc = get_or_create_nlcd_tile_cache(
            lu_source, _dem_path, verbose=verbose
        )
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


def _load_clutter_loss_table(path):
    """Parse clutter loss CSV → dict keyed by NLCD code int.

    Returns {nlcd_int: (type_str, clutter_ht_m, [L_low_vhf, L_hi_vhf,
    L_uhf, L_micro])}.  Returns an empty dict on any error.
    """
    table = {}
    if not path:
        return table
    try:
        with open(path, newline='') as _fh:
            reader = csv.DictReader(_fh)
            for row in reader:
                codes = [
                    int(c.strip())
                    for c in row['Land_Use_Codes'].split(';')
                    if c.strip()
                ]
                ht = float(row['Clutter_Height'])
                losses = [
                    float(row['Low_VHF_Loss']),
                    float(row['High_VHF_Loss']),
                    float(row['UHF_Loss']),
                    float(row['Microwave_Loss']),
                ]
                for code in codes:
                    table[code] = (row['Type'], ht, losses)
    except (FileNotFoundError, KeyError, ValueError):
        pass
    return table


def _rx_clutter_loss_db(nlcd_code, rx_height_m, freq_ghz, loss_table):
    """Return clutter loss (dB) at the receive location.

    Uses the NLCD code to find the entry in loss_table, selects the
    frequency band column, then adjusts for receive antenna height:
      - rx >= clutter_ht + 1 m  → loss = 0
      - clutter_ht/2 < rx < clutter_ht + 1  → loss = table_loss - 2
      - rx <= clutter_ht / 2  → loss = table_loss (full)
    """
    if nlcd_code is None or not loss_table:
        return 0.0
    entry = loss_table.get(int(nlcd_code))
    if entry is None:
        return 0.0
    type_str, clutter_ht, losses = entry
    if type_str == 'Open':
        return 0.0
    if freq_ghz <= 0.150:
        col = 0
    elif freq_ghz < 0.300:
        col = 1
    elif freq_ghz < 1.5:
        col = 2
    else:
        col = 3
    base_loss = losses[col]
    if rx_height_m >= clutter_ht + 1.0:
        return 0.0
    if rx_height_m > clutter_ht / 2.0:
        return max(0.0, base_loss - 2.0)
    return base_loss


def clutter_to_height(conversion_file,path_df):
    c2h = {}
    with open(conversion_file, mode="r") as f:
        for item in f:
            key,value = item.split(":",1)
            c2h[key.strip()] = value.strip()
    path_df["Clutter_Height"] = path_df["Land_Use"].astype(str).map(c2h)
    path_df["Clutter_Height"] = pd.to_numeric(
        path_df["Clutter_Height"], errors='coerce'
    ).fillna(0)
    return path_df


# Per-worker caches — each process starts empty and builds its own copy.
_worker_tif_cache: dict = {}
_worker_nlcd_cache: dict = {}
_worker_az_data = None
_worker_el_data = None
_worker_nlcd_file = None
_worker_clutter_loss: bool = False
_worker_cl_loss_table: dict = {}


def _worker_init(
    az_data, el_data, nlcd_file, tif_cache,
    _no_clutter, _clutter_loss, _cl_loss_table,
):
    """Called once per worker process to initialise per-process caches.

    tif_cache: pre-loaded DEM raster dict from the main process; workers
    start with tiles already in memory so no per-worker disk reads occur.
    _no_clutter / _clutter_loss: passed explicitly so workers always use
    the values that match the NLCD file (or None) prepared for this run.
    """
    global _worker_az_data, _worker_el_data
    global _worker_tif_cache, _worker_nlcd_cache, _worker_nlcd_file
    global no_clutter, _worker_clutter_loss, _worker_cl_loss_table
    _worker_az_data = az_data
    _worker_el_data = el_data
    _worker_tif_cache = tif_cache
    _worker_nlcd_cache = {}
    _worker_nlcd_file = nlcd_file
    no_clutter = _no_clutter
    _worker_clutter_loss = _clutter_loss
    _worker_cl_loss_table = _cl_loss_table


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

        # Apply receive-location clutter loss to raw field strength.
        _cl_db = 0.0
        if _worker_clutter_loss and _worker_nlcd_file is not None:
            _rx_pt = df_pe.iloc[[-1]].copy()
            _rx_pt = get_land_use(
                _worker_nlcd_file, _rx_pt,
                nlcd_data_cache=_worker_nlcd_cache,
            )
            _rx_nlcd = _rx_pt['Land_Use'].iloc[0]
            _cl_db = _rx_clutter_loss_db(
                _rx_nlcd, rcv_ant_hgt, f, _worker_cl_loss_table,
            )
        Ep_cl = Ep - _cl_db
        Ep_with_pattern = Ep_cl + pattern_loss_db
        recv_elev = round(float(df_pe['Elevation'].iloc[-1]), 1)

        return (
            idx,
            round(Ep_cl, 2), round(Ep_with_pattern, 2),
            round(pattern_el, 3), round(pattern_az, 3),
            recv_elev,
            None,
        )

    except (FileNotFoundError, ValueError) as exc:
        return idx, None, None, None, None, None, str(exc)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)

    # Avoid circular import at module level
    try:
        from P1812CovCalc.az_el_to_rx import analyze_rf_profile
        from P1812CovCalc.census_blocks import (
            load_census_blocks,
            population_file,
        )
        from P1812CovCalc.generate_receive_locations import (
            DEFAULT_RADIUS_KM as _DEF_R,
        )
        from P1812CovCalc.generate_receive_locations import (
            DEFAULT_RCV_HGT_M as _DEF_H,
        )
        from P1812CovCalc.generate_receive_locations import (
            DEFAULT_SPACING_M as _DEF_S,
        )
        from P1812CovCalc.generate_receive_locations import (
            _read_site_lonlat,
            write_receive_locations,
        )
        from P1812CovCalc.tilted_antenna import (
            get_tilted_field_cubic,
            load_pattern_csv,
        )
    except ImportError:
        from az_el_to_rx import analyze_rf_profile
        from census_blocks import (
            load_census_blocks,
            population_file,
        )
        from generate_receive_locations import (
            DEFAULT_RADIUS_KM as _DEF_R,
        )
        from generate_receive_locations import (
            DEFAULT_RCV_HGT_M as _DEF_H,
        )
        from generate_receive_locations import (
            DEFAULT_SPACING_M as _DEF_S,
        )
        from generate_receive_locations import (
            _read_site_lonlat,
            write_receive_locations,
        )
        from tilted_antenna import get_tilted_field_cubic, load_pattern_csv  # noqa: F401

    _RX_REQUIRED = {
        'site_name', 'extra_info', 'longitude', 'latitude', 'rcv_ant_hgt',
    }

    def _validate_rx_csv(path):
        """Return True if path is a CSV with the required receive-location headers."""
        try:
            with open(path, newline='') as _fv:
                _hdrs = csv.DictReader(_fv).fieldnames or []
            return _RX_REQUIRED.issubset(set(_hdrs))
        except OSError:
            return False

    def _reload_transmitter_conf(folder):
        """Reload transmitter.conf from folder; update all transmitter globals."""
        global study_folder, start_point, interval, climatic_zone
        global f, htg, pol, pL, sigmaL, Ptx
        global ant_tilt_heading, ant_tilt, p, no_clutter, clutter_loss, output_gpkg
        global _transmitter_conf_ok
        study_folder = folder
        _cfg.read(folder / 'transmitter.conf')
        if 'transmitter' not in _cfg:
            _transmitter_conf_ok = False
            return False
        _sl = _cfg['transmitter']['site_lon_lat'].split(',')
        start_point = (float(_sl[0]), float(_sl[1]))
        interval = int(_cfg['transmitter'].get('path_interval_m', 100))
        climatic_zone = int(_cfg['transmitter'].get('climatic_zone', 4))
        f = float(_cfg['transmitter']['frequency_ghz'])
        htg = float(_cfg['transmitter']['antenna_height_agl_m'])
        pol = int(_cfg['transmitter'].get('polarisation', 1))
        pL = float(_cfg['transmitter'].get('location_percentage', 50))
        sigmaL = float(
            _cfg['transmitter'].get('location_variability_db', 5.5)
        )
        Ptx = float(_cfg['transmitter']['erp_kw'])
        ant_tilt_heading = float(
            _cfg['transmitter']['antenna_tilt_heading_deg']
        )
        ant_tilt = float(_cfg['transmitter']['antenna_tilt_down_deg'])
        p = float(_cfg['transmitter'].get('time_percentage', 50))
        no_clutter = (
            _cfg['transmitter']
            .get('run_without_clutter', 'yes').strip().lower() == 'yes'
        )
        clutter_loss = (
            _cfg['transmitter']
            .get('run_clutter_loss', 'no').strip().lower() == 'yes'
        )
        output_gpkg = (
            _cfg['transmitter']
            .get('output_gpkg', 'no').strip().lower() == 'yes'
        )
        _transmitter_conf_ok = True
        return True

    def _save_study_folder_to_conf(folder):
        """Persist folder path to file_paths.conf."""
        _fp = _cfg_path
        _lines = _fp.read_text().splitlines()
        _fp.write_text(
            '\n'.join(
                (
                    line.split('=')[0] + '= ' + str(folder).rstrip('/') + '/'
                    if line.strip().startswith('study_folder')
                    else line
                )
                for line in _lines
            ) + '\n'
        )

    def _run_calculation(rx_file_path, rx_gen_spacing, pq, output_name=None):
        """Run the full study; posts progress messages to pq.

        Message types: ('status', str), ('progress', pct_str, eta_str),
        ('done', summary_str), ('error', traceback_str).

        If output_name is given it is used as the output file stem
        (without extension) in place of the default rx_file stem + '_out'.

        If rx_file_path is an existing output CSV (has field_strength_dBuV_m
        and pattern_azimuth_deg), P.1812 is skipped and the current
        antenna patterns are re-applied to the stored raw field strengths.
        """
        import traceback as _tb

        try:
            _output_dir = study_folder / 'output'
            _output_dir.mkdir(exist_ok=True)

            _out_stem = (
                output_name if output_name
                else rx_file_path.stem + '_out'
            )
            study_file = _output_dir / (_out_stem + '.csv')

            df_rx = pd.read_csv(rx_file_path)

            _is_reapply = (
                'pattern_azimuth_deg' in df_rx.columns
                and 'field_strength_dBuV_m' in df_rx.columns
            )

            if _is_reapply:
                try:
                    from P1812CovCalc.tilted_antenna import (
                        get_tilted_field_cubic,
                    )
                except ImportError:
                    from tilted_antenna import get_tilted_field_cubic

                def _rp_resolve(key):
                    val = (
                        _cfg['transmitter'].get(key)
                        if 'transmitter' in _cfg else None
                    ) or _cfg['paths'].get(key, '')
                    if not val:
                        return ''
                    p = Path(val)
                    return (
                        str(study_folder / p)
                        if not p.is_absolute() else val
                    )

                _az_data = load_pattern_csv(
                    _rp_resolve('azimuth_pattern'), verbose=False,
                )
                _el_path = _rp_resolve('elevation_pattern')
                if not _el_path and 'transmitter' in _cfg:
                    try:
                        from P1812CovCalc.fcc_facility import (
                            derive_elevation_pattern,
                        )
                    except ImportError:
                        from fcc_facility import derive_elevation_pattern
                    _svc = _cfg['transmitter'].get('service_type', '')
                    _ch = _cfg['transmitter'].get('channel', '')
                    _ebt = _cfg['transmitter'].get('ebt_deg', '0')
                    if _svc and _ch:
                        _el_path = derive_elevation_pattern(
                            _svc, _ch, _ebt, study_folder,
                        )
                if not _el_path:
                    raise ValueError(
                        'No elevation_pattern configured in transmitter.conf'
                    )
                _el_data = load_pattern_csv(_el_path, verbose=False)

                df_study = df_rx.copy()
                _total = len(df_study)
                pq.put((
                    'status',
                    f'Re-applying pattern to {_total:,} locations…',
                ))
                _report_every = max(1, _total // 100)
                for _ri, (_ridx, _rrow) in enumerate(df_study.iterrows()):
                    _pat_az = float(_rrow['pattern_azimuth_deg'])
                    _pat_el = float(_rrow['pattern_elevation_deg'])
                    _rel = get_tilted_field_cubic(
                        _pat_az, _pat_el, ant_tilt_heading, ant_tilt,
                        verbose=False,
                        az_data=_az_data, el_data=_el_data,
                    )
                    _comb = _rel['combined']
                    _loss = (
                        20.0 * math.log10(_comb)
                        if _comb > 0.0 else float('-inf')
                    )
                    df_study.at[
                        _ridx, 'field_strength_with_pattern_dBuV_m'
                    ] = round(
                        float(_rrow['field_strength_dBuV_m']) + _loss, 2,
                    )
                    if _ri + 1 == _total or (_ri + 1) % _report_every == 0:
                        _pct = (
                            f'{100*(_ri+1)/_total:.1f}%'
                            f'  ({_ri+1:,}/{_total:,})'
                        )
                        pq.put(('progress', _pct, ''))

                pq.put(('status', 'Writing output files…'))
                _version = _next_version(_output_dir)
                _stem = re.sub(r'_v\d+$', '', study_file.stem)
                study_file = _output_dir / f'{_stem}_v{_version}.csv'
                df_study = _population_columns_last(df_study)
                df_study.to_csv(study_file, index=False)
                print(f'\nResults written to {study_file.name}')
                _summary = [
                    f'Source:    {rx_file_path.name}',
                    f'Results:   {study_file.name}',
                ]
                if output_gpkg:
                    try:
                        import geopandas as _gpd_ra
                        from shapely.geometry import Point as _Pt_ra
                        _gpkg_ra = study_file.with_suffix('.gpkg')
                        _gdf_tx_ra = _gpd_ra.GeoDataFrame(
                            {
                                'label': [study_folder.name],
                                'site_lon_lat': [
                                    _cfg['transmitter']['site_lon_lat']
                                ],
                                'frequency_ghz': [f],
                                'erp_kw': [Ptx],
                                'antenna_height_agl_m': [htg],
                            },
                            geometry=[_Pt_ra(start_point[0], start_point[1])],
                            crs='EPSG:4326',
                        )
                        _gdf_tx_ra.to_file(
                            _gpkg_ra, layer='transmitter', driver='GPKG',
                        )
                        _gpd_ra.GeoDataFrame(
                            df_study,
                            geometry=_gpd_ra.points_from_xy(
                                df_study['longitude'], df_study['latitude'],
                            ),
                            crs='EPSG:4326',
                        ).to_file(
                            _gpkg_ra,
                            layer=f'{study_folder.name}_v{_version}',
                            driver='GPKG',
                        )
                        print(f'GeoPackage written to {_gpkg_ra.name}')
                        _summary.append(f'GeoPackage: {_gpkg_ra.name}')
                    except ImportError:
                        print(
                            'geopandas not installed'
                            ' — skipping GeoPackage output.'
                        )
                _run_dt = datetime.datetime.now().strftime(
                    '%Y-%m-%d %H:%M:%S'
                )
                _txt_ra = study_file.with_suffix('.txt')
                _txt_ra.write_text(
                    '\n'.join([
                        'P1812CovCalc Re-apply Pattern',
                        f'Run date/time : {_run_dt}',
                        f'source_csv    = {rx_file_path}',
                        f'output_csv    = {study_file.name}',
                    ]) + '\n'
                )
                _summary.append(f'Settings:   {_txt_ra.name}')
                pq.put(('done', '\n'.join(_summary)))
                return
            _study_existed = study_file.exists()
            _needs_rebuild = not _study_existed
            if not _needs_rebuild:
                _df_ex = pd.read_csv(study_file)
                _result_cols = {
                    'field_strength_dBuV_m',
                    'field_strength_with_pattern_dBuV_m',
                    'pattern_elevation_deg',
                    'pattern_azimuth_deg',
                    'receive_elevation_m',
                }
                _in_cols = [
                    c for c in df_rx.columns if c not in _result_cols
                ]
                _ex_cols = [c for c in _in_cols if c in _df_ex.columns]
                _needs_rebuild = (
                    len(_df_ex) != len(df_rx)
                    or not df_rx[_in_cols].reset_index(drop=True).equals(
                        _df_ex[_ex_cols].reset_index(drop=True)
                    )
                )

            _archive_n = None
            pq.put(('status', 'Preparing study...'))
            if _needs_rebuild:
                print('Calculating paths', flush=True)
                if _study_existed:
                    _archive_n = 1
                    while True:
                        _archive = study_file.with_name(
                            f'{study_file.stem}_{_archive_n}'
                            f'{study_file.suffix}'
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
                    'pattern_azimuth_deg',
                    'receive_elevation_m',
                ):
                    if col not in df_rx.columns:
                        df_rx[col] = ''
                df_rx.to_csv(study_file, index=False)
                print(
                    f'Created {study_file.name} from {rx_file_path.name}'
                )

            df_study = pd.read_csv(study_file)
            _verbose = len(df_study) == 1

            # Pattern paths: transmitter.conf takes precedence; relative paths
            # are resolved against the study folder.
            def _resolve_pattern(key):
                val = (
                    _cfg['transmitter'].get(key)
                    if 'transmitter' in _cfg else None
                ) or _cfg['paths'].get(key, '')
                if not val:
                    return ''
                p = Path(val)
                return str(study_folder / p) if not p.is_absolute() else val

            _az_data = load_pattern_csv(
                _resolve_pattern('azimuth_pattern'), verbose=_verbose
            )
            _el_path = _resolve_pattern('elevation_pattern')
            if not _el_path and 'transmitter' in _cfg:
                try:
                    from P1812CovCalc.fcc_facility import (
                        derive_elevation_pattern,
                    )
                except ImportError:
                    from fcc_facility import derive_elevation_pattern
                _svc = _cfg['transmitter'].get('service_type', '')
                _ch = _cfg['transmitter'].get('channel', '')
                _ebt = _cfg['transmitter'].get('ebt_deg', '0')
                if _svc and _ch:
                    _el_path = derive_elevation_pattern(
                        _svc, _ch, _ebt, study_folder,
                    )
                    if _el_path:
                        _cfg['transmitter']['elevation_pattern'] = _el_path
                        _conf_path = study_folder / 'transmitter.conf'
                        with open(_conf_path, 'w', encoding='utf-8') as _f:
                            _cfg.write(_f)
            if not _el_path:
                raise ValueError(
                    'No elevation_pattern configured in transmitter.conf'
                )
            _el_data = load_pattern_csv(_el_path, verbose=_verbose)

            _missing_tiles: list = []

            # Check for missing DEM tiles and download them if available.
            try:
                from P1812CovCalc.usgs_dem_download import (
                    download_tiles,
                    find_missing_tile_ids,
                    is_valid_tile,
                )
            except ImportError:
                from usgs_dem_download import (
                    download_tiles,
                    find_missing_tile_ids,
                    is_valid_tile,
                )
            _locs_lonlat = [
                (float(r.longitude), float(r.latitude))
                for r in df_study.itertuples(index=False)
            ]
            _need = find_missing_tile_ids(tif_dir, start_point, _locs_lonlat)
            _downloadable = sorted(t for t in _need if is_valid_tile(t))
            if _downloadable:
                _n_dl = len(_downloadable)
                pq.put((
                    'status',
                    f'Downloading {_n_dl} missing DEM tile(s)...',
                ))
                print(
                    f'Downloading {_n_dl} missing DEM tile(s): '
                    + ', '.join(_downloadable),
                    flush=True,
                )

                def _dl_progress(tile_id, idx, total):
                    pq.put((
                        'status',
                        (f'Downloading DEM tile {idx + 1}/{total}:'
                         f' {tile_id}'),
                    ))
                    print(
                        f'  [{idx + 1}/{total}] {tile_id}',
                        flush=True,
                    )

                download_tiles(_downloadable, tif_dir, _dl_progress)

            # Scan all locations for unique DEM tile sets
            _scan_tile_combos: set = set()
            _scan_dem_paths: set = set()
            for _loc_row in df_study.itertuples(index=False):
                _end_pt = (
                    float(_loc_row.longitude), float(_loc_row.latitude)
                )
                try:
                    _tiles = find_tif_tiles(tif_dir, start_point, _end_pt)
                    _scan_tile_combos.add(
                        tuple(sorted(str(_p) for _p in _tiles))
                    )
                    _scan_dem_paths.update(_tiles)
                except FileNotFoundError:
                    pass

            if no_clutter and not clutter_loss:
                _study_nlcd_file = None
                pq.put((
                    'status', 'Clutter disabled — NLCD will not be loaded.',
                ))
                print('Clutter disabled — NLCD data will not be loaded.')
            else:
                pq.put(('status', 'Building NLCD tile cache...'))
                _study_nlcd_file = get_study_nlcd_from_tile_caches(
                    LU_file, list(_scan_dem_paths), verbose=True,
                )

            _n_combos = len(_scan_tile_combos)
            pq.put((
                'status', f'Pre-loading {_n_combos} DEM tile set(s)...',
            ))
            print(
                f'Pre-loading {_n_combos} DEM tile set(s) ...', flush=True,
            )
            _preloaded_tif_cache: dict = {}
            for _combo in _scan_tile_combos:
                _combo_paths = list(_combo)
                if len(_combo_paths) == 1:
                    with rasterio.open(_combo_paths[0]) as _src:
                        _preloaded_tif_cache[_combo] = (
                            _src.read(1), _src.crs, _src.transform,
                            _src.height, _src.width,
                        )
                else:
                    _dss = [rasterio.open(_cp) for _cp in _combo_paths]
                    try:
                        _mrg, _tfm = rasterio_merge(_dss)
                        _preloaded_tif_cache[_combo] = (
                            _mrg[0], _dss[0].crs, _tfm,
                            _mrg[0].shape[0], _mrg[0].shape[1],
                        )
                    finally:
                        for _ds in _dss:
                            _ds.close()

            _cl_loss_table = (
                _load_clutter_loss_table(Clutter_Loss_Lookup)
                if clutter_loss else {}
            )

            if _verbose:
                # Single location: sequential
                _tif_cache: dict = _preloaded_tif_cache
                _nlcd_data_cache: dict = {}
                for idx, _loc in df_study.iterrows():
                    end_point = (
                        float(_loc['longitude']), float(_loc['latitude'])
                    )
                    hrg = float(_loc['rcv_ant_hgt'])
                    try:
                        tif_files = find_tif_tiles(
                            tif_dir, start_point, end_point
                        )
                        df_pe = extract_elevation_along_path(
                            tif_files, start_point, end_point, interval,
                            verbose=False, tif_cache=_tif_cache,
                        )
                        if no_clutter:
                            df_path = df_pe.copy()
                            df_path['Land_Use'] = None
                            df_path['Clutter_Height'] = 0.0
                        else:
                            df_path = get_land_use(
                                _study_nlcd_file, df_pe,
                                nlcd_data_cache=_nlcd_data_cache,
                            )
                            df_path = clutter_to_height(
                                Clutter_height_lookup, df_path
                            )
                        _path_end_km = df_path['Distance_KM'].max()
                        df_path.loc[
                            df_path['Distance_KM']
                            > _path_end_km - _CLUTTER_CLEAR_END_KM,
                            'Clutter_Height',
                        ] = 0.0
                        d = df_path['Distance_KM'].to_numpy(dtype='d')
                        h = df_path['Elevation'].to_numpy(dtype='d')
                        R = df_path['Clutter_Height'].to_numpy(dtype='d')
                        zone = np.full(
                            len(df_path), climatic_zone, dtype='d'
                        )
                        _lb, Ep = P1812.bt_loss(
                            f, p, d, h, R, zone, htg, hrg, pol,
                            start_point[1], float(_loc['latitude']),
                            start_point[0], float(_loc['longitude']),
                            pL=pL, sigmaL=sigmaL, Ptx=Ptx,
                        )
                        _az_coords = list(zip(
                            df_pe['Latitude_DD'], df_pe['Longitude_DD'],
                        ))
                        _az_elevations = df_pe['Elevation'].tolist()
                        _az_elevations[0] += htg
                        _az_elevations[-1] += hrg
                        az_el = analyze_rf_profile(_az_coords, _az_elevations)
                        if az_el['is_obstructed']:
                            pattern_az = (
                                az_el['first_obstruction_azimuth_deg']
                            )
                            pattern_el = (
                                az_el[
                                    'first_obstruction_elevation_angle_deg'
                                ]
                            )
                        else:
                            pattern_az = az_el['end_azimuth_deg']
                            pattern_el = az_el['end_elevation_angle_deg']
                        rel_field = get_tilted_field_cubic(
                            pattern_az, pattern_el,
                            ant_tilt_heading, ant_tilt,
                            verbose=True,
                            az_data=_az_data, el_data=_el_data,
                        )
                        combined = rel_field['combined']
                        pattern_loss_db = (
                            20.0 * math.log10(combined)
                            if combined > 0.0 else float('-inf')
                        )

                        # Receive-location clutter loss applied to Ep.
                        _cl_db = 0.0
                        if clutter_loss and _study_nlcd_file is not None:
                            _rx_pt = df_pe.iloc[[-1]].copy()
                            _rx_pt = get_land_use(
                                _study_nlcd_file, _rx_pt,
                                nlcd_data_cache=_nlcd_data_cache,
                            )
                            _rx_nlcd = _rx_pt['Land_Use'].iloc[0]
                            _cl_db = _rx_clutter_loss_db(
                                _rx_nlcd, hrg, f, _cl_loss_table,
                            )
                        Ep_cl = Ep - _cl_db
                        df_study.at[idx, 'field_strength_dBuV_m'] = round(
                            Ep_cl, 2
                        )
                        df_study.at[
                            idx, 'field_strength_with_pattern_dBuV_m'
                        ] = round(Ep_cl + pattern_loss_db, 2)
                        df_study.at[
                            idx, 'pattern_elevation_deg'
                        ] = round(pattern_el, 3)
                        df_study.at[
                            idx, 'pattern_azimuth_deg'
                        ] = round(pattern_az, 3)
                        df_study.at[idx, 'receive_elevation_m'] = round(
                            float(df_pe['Elevation'].iloc[-1]), 1
                        )
                    except (FileNotFoundError, ValueError) as exc:
                        _missing_tiles.append(str(exc))
                        print(f'  Skipping location {idx}: {exc}')
            else:
                # Multi-location: parallel via ProcessPoolExecutor
                n_workers = min(len(df_study), os.cpu_count() or 1)
                _task_args = [
                    (idx, float(row['longitude']), float(row['latitude']),
                     float(row['rcv_ant_hgt']))
                    for idx, row in df_study.iterrows()
                ]
                _chunk_size = max(1, len(_task_args) // (n_workers * 4))
                _total_locs = len(_task_args)
                _done_count = 0
                _t_start = time.monotonic()
                _report_every = max(1, _total_locs // 100)

                pq.put((
                    'status',
                    f'Running {_total_locs:,} locations on {n_workers} workers...',
                ))
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_worker_init,
                    initargs=(
                        _az_data, _el_data, _study_nlcd_file,
                        _preloaded_tif_cache, no_clutter,
                        clutter_loss, _cl_loss_table,
                    ),
                ) as executor:
                    for (
                        idx, fs_raw, fs, el, az, recv_elev, missing
                    ) in executor.map(
                        _compute_location, _task_args,
                        chunksize=_chunk_size,
                    ):
                        _done_count += 1
                        if missing is not None:
                            _missing_tiles.append(missing)
                            continue
                        df_study.at[
                            idx, 'field_strength_dBuV_m'
                        ] = fs_raw
                        df_study.at[
                            idx, 'field_strength_with_pattern_dBuV_m'
                        ] = fs
                        df_study.at[idx, 'pattern_elevation_deg'] = el
                        df_study.at[idx, 'pattern_azimuth_deg'] = az
                        df_study.at[idx, 'receive_elevation_m'] = recv_elev
                        if (
                            _done_count % _report_every == 0
                            or _done_count == _total_locs
                        ):
                            _elapsed = time.monotonic() - _t_start
                            _remaining = (
                                _elapsed
                                * (_total_locs - _done_count)
                                / _done_count
                            )
                            _rm, _rs = divmod(int(_remaining), 60)
                            _pct = 100.0 * _done_count / _total_locs
                            _pct_str = (
                                f'{_pct:.1f}%'
                                f'  ({_done_count:,}/{_total_locs:,})'
                            )
                            _eta_str = f'~{_rm}m {_rs:02d}s remaining'
                            print(
                                f'\r  {_pct_str}  {_eta_str}   ',
                                end='', flush=True,
                            )
                            pq.put((
                                'progress', _pct_str, _eta_str,
                            ))
                print()  # newline after progress line

            if _missing_tiles:
                _skip_idx = df_study[
                    df_study['field_strength_with_pattern_dBuV_m'].eq('')
                    | df_study[
                        'field_strength_with_pattern_dBuV_m'
                    ].isna()
                ].index
                df_study = df_study.drop(
                    index=_skip_idx
                ).reset_index(drop=True)

            pq.put(('status', 'Writing output files...'))
            df_study = _population_columns_last(df_study)
            df_study.to_csv(study_file, index=False)
            print(f'\nResults written to {study_file.name}')
            _summary = [f'Results:   {study_file.name}']

            if output_gpkg:
                try:
                    import geopandas as gpd
                    from shapely.geometry import Point

                    _gpkg_file = study_file.with_suffix('.gpkg')
                    if _gpkg_file.exists() and _archive_n is not None:
                        _gpkg_arch = _gpkg_file.with_name(
                            f'{_gpkg_file.stem}_{_archive_n}'
                            f'{_gpkg_file.suffix}'
                        )
                        _gpkg_file.rename(_gpkg_arch)
                        print(
                            f'Renamed {_gpkg_file.name}'
                            f' to {_gpkg_arch.name}'
                        )

                    _gdf_tx = gpd.GeoDataFrame(
                        {
                            'label': [study_folder.name],
                            'site_lon_lat': [
                                _cfg['transmitter']['site_lon_lat']
                            ],
                            'frequency_ghz': [f],
                            'erp_kw': [Ptx],
                            'antenna_height_agl_m': [htg],
                        },
                        geometry=[Point(start_point[0], start_point[1])],
                        crs='EPSG:4326',
                    )
                    _gdf_tx.to_file(
                        _gpkg_file, layer='transmitter', driver='GPKG'
                    )
                    _gdf_study = gpd.GeoDataFrame(
                        df_study,
                        geometry=gpd.points_from_xy(
                            df_study['longitude'], df_study['latitude']
                        ),
                        crs='EPSG:4326',
                    )
                    _gdf_study.to_file(
                        _gpkg_file,
                        layer=study_folder.name,
                        driver='GPKG',
                    )
                    print(f'GeoPackage written to {_gpkg_file.name}')
                    _summary.append(f'GeoPackage: {_gpkg_file.name}')
                except ImportError:
                    print(
                        'geopandas not installed'
                        ' — skipping GeoPackage output.'
                    )

            _txt_file = study_file.with_suffix('.txt')
            if _txt_file.exists() and _archive_n is not None:
                _txt_arch = _txt_file.with_name(
                    f'{_txt_file.stem}_{_archive_n}{_txt_file.suffix}'
                )
                _txt_file.rename(_txt_arch)
                print(f'Renamed {_txt_file.name} to {_txt_arch.name}')
            _gpkg_name = (
                study_file.with_suffix('.gpkg').name
                if output_gpkg else 'n/a'
            )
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
                f'input_file  = {rx_file_path.name}',
                f'output_csv  = {study_file.name}',
                f'output_gpkg = {_gpkg_name}',
                *(
                    [f'point_spacing_m = {rx_gen_spacing:g}']
                    if rx_gen_spacing is not None else []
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
                f'run_clutter_loss       = {"yes" if clutter_loss else "no"}',
                f'output_gpkg            = {"yes" if output_gpkg else "no"}',
            ]
            _txt_file.write_text('\n'.join(_txt_lines) + '\n')
            print(f'Settings written to {_txt_file.name}')
            _summary.append(f'Settings:   {_txt_file.name}')

            if _missing_tiles:
                _n_skip = len(_missing_tiles)
                _uniq = sorted(set(_missing_tiles))
                print(f'\nSkipped {_n_skip} location(s) — missing DEM tiles:')
                for _msg in _uniq:
                    print(f'  {_msg}')
                _summary.append(
                    f'\nSkipped {_n_skip} location(s)'
                    ' — see terminal for details.'
                )

            pq.put(('done', '\n'.join(_summary)))

        except Exception:  # noqa: BLE001
            pq.put(('error', _tb.format_exc()))

    # ----------------------------------------------------------------
    # Headless mode (--no-select)
    # ----------------------------------------------------------------
    if '--no-select' in sys.argv:
        _input_dir = study_folder / 'input'
        _output_dir = study_folder / 'output'
        _input_dir.mkdir(exist_ok=True)
        _output_dir.mkdir(exist_ok=True)
        rx_file = _input_dir / 'receive_locations.csv'
        if not rx_file.exists():
            print(
                f'No receive_locations.csv found in {_input_dir}. Exiting.'
            )
            sys.exit(1)
        _hq: queue.Queue = queue.Queue()
        _run_calculation(rx_file, None, _hq)
        sys.exit(0)

    # ----------------------------------------------------------------
    # GUI mode
    # ----------------------------------------------------------------
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk

    class _FilePicker(tk.Toplevel):
        """Modal file picker that hides dot-files and sorts newest first.

        result is set to the chosen file path string, or None on cancel.
        """

        def __init__(self, parent, title='Select file',
                     initialdir=None, filetypes=None):
            """filetypes: list of (label, '*.ext') pairs, or None for all."""
            super().__init__(parent)
            self.title(title)
            self.result = None
            self._filetypes = filetypes or []
            self._current = Path(
                initialdir if initialdir else Path.home()
            ).expanduser()
            self.resizable(True, True)
            self.minsize(540, 380)
            self.transient(parent)
            self._build()
            self._populate()
            self.grab_set()
            self.lift()
            self.focus_force()

        def _build(self):
            # --- Navigation bar ---
            _nav = tk.Frame(self)
            _nav.pack(fill='x', padx=8, pady=(8, 0))
            tk.Button(
                _nav, text='↑ Up', width=6, command=self._go_up,
            ).pack(side='left')
            self._path_var = tk.StringVar()
            tk.Entry(
                _nav, textvariable=self._path_var, state='readonly',
            ).pack(side='left', fill='x', expand=True, padx=(6, 0))

            # --- File list ---
            _lf = tk.Frame(self)
            _lf.pack(fill='both', expand=True, padx=8, pady=4)
            _sb = tk.Scrollbar(_lf, orient='vertical')
            _sb.pack(side='right', fill='y')
            self._tree = ttk.Treeview(
                _lf, columns=('modified',),
                show='headings', selectmode='browse',
                yscrollcommand=_sb.set,
            )
            self._tree.heading('modified', text='Modified', anchor='w')
            self._tree.column('modified', width=150, stretch=False)
            self._tree.heading(
                'modified', text='Name / Modified', anchor='w',
            )
            # Use a two-column layout: name + date
            self._tree['columns'] = ('name', 'modified')
            self._tree.heading('name', text='Name', anchor='w')
            self._tree.heading('modified', text='Modified', anchor='w')
            self._tree.column('name', width=320, stretch=True)
            self._tree.column('modified', width=150, stretch=False)
            self._tree['show'] = 'headings'
            self._tree.pack(side='left', fill='both', expand=True)
            _sb.config(command=self._tree.yview)
            self._tree.bind('<Double-1>', self._on_double)
            self._tree.bind('<<TreeviewSelect>>', self._on_select)
            self._tree.tag_configure('dir', foreground='#0055cc')

            # --- Filename entry ---
            _ff = tk.Frame(self)
            _ff.pack(fill='x', padx=8, pady=(0, 4))
            tk.Label(_ff, text='File:', width=5, anchor='e').pack(side='left')
            self._fname_var = tk.StringVar()
            tk.Entry(_ff, textvariable=self._fname_var).pack(
                side='left', fill='x', expand=True, padx=(4, 0),
            )

            # --- Buttons ---
            _bf = tk.Frame(self)
            _bf.pack(pady=(0, 10))
            tk.Button(
                _bf, text='OK', width=10, command=self._on_ok,
            ).pack(side='left', padx=6)
            tk.Button(
                _bf, text='Cancel', width=10, command=self.destroy,
            ).pack(side='left', padx=6)
            self.bind('<Return>', lambda _e: self._on_ok())
            self.bind('<Escape>', lambda _e: self.destroy())

        def _populate(self):
            self._tree.delete(*self._tree.get_children())
            while not self._current.exists():
                _parent = self._current.parent
                if _parent == self._current:
                    self._current = Path.home()
                    break
                self._current = _parent
            self._path_var.set(str(self._current))
            try:
                _entries = list(self._current.iterdir())
            except PermissionError:
                return
            _entries = [e for e in _entries if not e.name.startswith('.')]
            _dirs = sorted(
                [e for e in _entries if e.is_dir()],
                key=lambda e: e.stat().st_mtime, reverse=True,
            )
            _files = sorted(
                [e for e in _entries if e.is_file()],
                key=lambda e: e.stat().st_mtime, reverse=True,
            )
            if self._filetypes:
                _exts = {
                    pat.lstrip('*').lower()
                    for _, pat in self._filetypes
                    if pat not in ('*', '*.*')
                }
                if _exts:
                    _files = [
                        f for f in _files
                        if f.suffix.lower() in _exts
                    ]
            _fmt = '%Y-%m-%d  %H:%M'
            for _d in _dirs:
                _mt = datetime.datetime.fromtimestamp(
                    _d.stat().st_mtime,
                ).strftime(_fmt)
                self._tree.insert(
                    '', 'end', iid=str(_d),
                    values=(f'[{_d.name}]', _mt), tags=('dir',),
                )
            for _f in _files:
                _mt = datetime.datetime.fromtimestamp(
                    _f.stat().st_mtime,
                ).strftime(_fmt)
                self._tree.insert(
                    '', 'end', iid=str(_f),
                    values=(_f.name, _mt), tags=('file',),
                )

        def _go_up(self):
            _p = self._current.parent
            if _p != self._current:
                self._current = _p
                self._fname_var.set('')
                self._populate()

        def _on_double(self, _event):
            _sel = self._tree.selection()
            if not _sel:
                return
            _p = Path(_sel[0])
            if _p.is_dir():
                self._current = _p
                self._fname_var.set('')
                self._populate()
            else:
                self._fname_var.set(_p.name)
                self._on_ok()

        def _on_select(self, _event):
            _sel = self._tree.selection()
            if _sel:
                _p = Path(_sel[0])
                if _p.is_file():
                    self._fname_var.set(_p.name)

        def _on_ok(self):
            _name = self._fname_var.get().strip()
            if not _name:
                return
            _candidate = self._current / _name
            if _candidate.is_file():
                self.result = str(_candidate)
                self.destroy()

    class _DirPicker(tk.Toplevel):
        """Modal directory picker that hides dot-directories, newest first.

        result is set to the chosen directory path string, or None on cancel.
        """

        def __init__(self, parent, title='Select folder', initialdir=None):
            super().__init__(parent)
            self.title(title)
            self.result = None
            self._current = Path(
                initialdir if initialdir else Path.home()
            ).expanduser()
            self.resizable(True, True)
            self.minsize(480, 340)
            self.transient(parent)
            self._build()
            self._populate()
            self.grab_set()
            self.lift()
            self.focus_force()

        def _build(self):
            _nav = tk.Frame(self)
            _nav.pack(fill='x', padx=8, pady=(8, 0))
            tk.Button(
                _nav, text='↑ Up', width=6, command=self._go_up,
            ).pack(side='left')
            self._path_var = tk.StringVar()
            tk.Entry(
                _nav, textvariable=self._path_var, state='readonly',
            ).pack(side='left', fill='x', expand=True, padx=(6, 0))

            _lf = tk.Frame(self)
            _lf.pack(fill='both', expand=True, padx=8, pady=4)
            _sb = tk.Scrollbar(_lf, orient='vertical')
            _sb.pack(side='right', fill='y')
            self._tree = ttk.Treeview(
                _lf, columns=('modified',),
                show='headings', selectmode='browse',
                yscrollcommand=_sb.set,
            )
            self._tree.heading('modified', text='Folder / Modified', anchor='w')
            self._tree['columns'] = ('name', 'modified')
            self._tree.heading('name', text='Folder', anchor='w')
            self._tree.heading('modified', text='Modified', anchor='w')
            self._tree.column('name', width=300, stretch=True)
            self._tree.column('modified', width=150, stretch=False)
            self._tree['show'] = 'headings'
            self._tree.pack(side='left', fill='both', expand=True)
            _sb.config(command=self._tree.yview)
            self._tree.bind('<Double-1>', self._on_double)

            _lbl = tk.Label(
                self,
                text='Double-click to navigate; press OK to select current folder.',
                fg='#555',
            )
            _lbl.pack(pady=(0, 2))

            _bf = tk.Frame(self)
            _bf.pack(pady=(0, 10))
            tk.Button(
                _bf, text='OK', width=10, command=self._on_ok,
            ).pack(side='left', padx=6)
            tk.Button(
                _bf, text='Cancel', width=10, command=self.destroy,
            ).pack(side='left', padx=6)
            self.bind('<Return>', lambda _e: self._on_ok())
            self.bind('<Escape>', lambda _e: self.destroy())

        def _populate(self):
            self._tree.delete(*self._tree.get_children())
            while not self._current.exists():
                _parent = self._current.parent
                if _parent == self._current:
                    self._current = Path.home()
                    break
                self._current = _parent
            self._path_var.set(str(self._current))
            try:
                _entries = list(self._current.iterdir())
            except PermissionError:
                return
            _dirs = sorted(
                [e for e in _entries
                 if e.is_dir() and not e.name.startswith('.')],
                key=lambda e: e.stat().st_mtime, reverse=True,
            )
            _fmt = '%Y-%m-%d  %H:%M'
            for _d in _dirs:
                _mt = datetime.datetime.fromtimestamp(
                    _d.stat().st_mtime,
                ).strftime(_fmt)
                self._tree.insert(
                    '', 'end', iid=str(_d), values=(_d.name, _mt),
                )

        def _go_up(self):
            _p = self._current.parent
            if _p != self._current:
                self._current = _p
                self._populate()

        def _on_double(self, _event):
            _sel = self._tree.selection()
            if _sel:
                self._current = Path(_sel[0])
                self._populate()

        def _on_ok(self):
            _sel = self._tree.selection()
            if _sel:
                self.result = str(Path(_sel[0]))
            else:
                self.result = str(self._current)
            self.destroy()

    class StudyApp:
        """Persistent main window for the P1812CovCalc study workflow.

        Shows a settings dashboard before calculation, live progress
        during the run, and Close / New Study after completion.
        """

        def __init__(self, root):
            self.root = root
            self.root.title('P1812CovCalc')
            self.root.resizable(False, False)
            self.rx_file = None
            self.rx_gen_spacing = None
            self.rx_output_name = None
            self._pq: queue.Queue = queue.Queue()
            self._calc_thread = None
            self._build_menu()
            self._build_setup_frame()
            self._build_calc_frame()
            self._build_done_frame()

        def _build_menu(self):
            _mb = tk.Menu(self.root)
            _create_menu = tk.Menu(_mb, tearoff=0)
            _create_menu.add_command(
                label='Create from FCC facility CSV file…',
                command=self._on_fcc_csv,
            )
            _mb.add_cascade(label='Create a study', menu=_create_menu)
            self.root.config(menu=_mb)

        # --- Frame builders ---

        def _build_setup_frame(self):
            f = tk.Frame(self.root, padx=14, pady=10)
            self._setup_frame = f
            tk.Label(
                f, text='P1812CovCalc', font=('', 12, 'bold'),
            ).grid(row=0, column=0, columnspan=2, pady=(0, 8))

            self._lv_folder = self._info_row(f, 1, 'Study Folder:')
            self._lv_rx = self._info_row(f, 2, 'Locations File:')
            self._lv_points = self._info_row(f, 3, 'Points:')
            self._lv_spacing = self._info_row(f, 4, 'Path Spacing:')
            self._lv_clutter = self._info_row(f, 5, 'Clutter:')

            tk.Frame(f, height=1, bg='#aaa').grid(
                row=6, column=0, columnspan=2, sticky='ew', pady=7,
            )

            _bf = tk.Frame(f)
            _bf.grid(row=7, column=0, columnspan=2)
            _brow1 = tk.Frame(_bf)
            _brow1.pack()
            tk.Button(
                _brow1, text='Open Folder', width=16,
                command=self._on_change_folder,
            ).pack(side='left', padx=4, pady=2)
            tk.Button(
                _brow1, text='New Folder…', width=16,
                command=self._on_new_folder,
            ).pack(side='left', padx=4, pady=2)
            _brow2 = tk.Frame(_bf)
            _brow2.pack()
            tk.Button(
                _brow2, text='Change Locations', width=16,
                command=self._on_change_locations,
            ).pack(side='left', padx=4, pady=2)
            tk.Button(
                _brow2, text='Settings', width=16,
                command=self._on_settings,
            ).pack(side='left', padx=4, pady=2)

            tk.Frame(f, height=1, bg='#aaa').grid(
                row=8, column=0, columnspan=2, sticky='ew', pady=7,
            )

            self._calc_btn = tk.Button(
                f, text='Calculate Coverage',
                command=self._on_calculate,
                width=22, font=('', 10, 'bold'),
                state='disabled',
            )
            self._calc_btn.grid(
                row=9, column=0, columnspan=2, pady=(0, 4),
            )

        def _info_row(self, parent, row, label):
            """Add a label+value row; return the StringVar for the value."""
            tk.Label(
                parent, text=label, anchor='e', width=16,
            ).grid(row=row, column=0, sticky='e', pady=2, padx=(0, 4))
            sv = tk.StringVar(value='—')
            tk.Label(
                parent, textvariable=sv, anchor='w', width=36,
            ).grid(row=row, column=1, sticky='w', pady=2)
            return sv

        def _build_calc_frame(self):
            f = tk.Frame(self.root, padx=14, pady=10)
            self._calc_frame = f
            tk.Label(
                f, text='Calculating…', font=('', 12, 'bold'),
            ).grid(row=0, column=0, columnspan=2, pady=(0, 6))

            self._cv_folder = self._info_row(f, 1, 'Study Folder:')
            self._cv_rx = self._info_row(f, 2, 'Locations File:')

            tk.Frame(f, height=1, bg='#aaa').grid(
                row=3, column=0, columnspan=2, sticky='ew', pady=7,
            )

            self._sv_status = tk.StringVar(value='Starting…')
            self._sv_progress = tk.StringVar(value='')
            self._sv_eta = tk.StringVar(value='')
            tk.Label(
                f, textvariable=self._sv_status, anchor='w',
            ).grid(row=4, column=0, columnspan=2, sticky='w')
            tk.Label(
                f, textvariable=self._sv_progress, anchor='w',
            ).grid(row=5, column=0, columnspan=2, sticky='w')
            tk.Label(
                f, textvariable=self._sv_eta, anchor='w',
            ).grid(row=6, column=0, columnspan=2, sticky='w')

        def _build_done_frame(self):
            f = tk.Frame(self.root, padx=14, pady=10)
            self._done_frame = f
            tk.Label(
                f, text='Study Complete', font=('', 12, 'bold'),
            ).pack(pady=(0, 6))
            self._sv_done = tk.StringVar(value='')
            tk.Label(
                f, textvariable=self._sv_done,
                justify='left', anchor='w',
            ).pack(fill='x', pady=4)
            tk.Frame(f, height=1, bg='#aaa').pack(fill='x', pady=7)
            _bf = tk.Frame(f)
            _bf.pack()
            tk.Button(
                _bf, text='Close', width=12,
                command=self.root.destroy,
            ).pack(side='left', padx=8)
            tk.Button(
                _bf, text='New Study', width=12,
                command=self._on_new_study,
            ).pack(side='left', padx=8)

        # --- Frame switching ---

        def _show_setup(self):
            self._calc_frame.pack_forget()
            self._done_frame.pack_forget()
            self._setup_frame.pack()
            self._update_info()
            self.root.deiconify()
            self.root.lift()

        def _show_calc(self):
            self._setup_frame.pack_forget()
            self._done_frame.pack_forget()
            self._cv_folder.set(
                study_folder.name if study_folder else '—'
            )
            _rx_lbl = self.rx_file.name if self.rx_file else '—'
            if self.rx_file:
                try:
                    with open(self.rx_file) as _fh:
                        _n = sum(1 for _ in _fh) - 1
                    _rx_lbl += f'  ({_n:,} pts)'
                except OSError:
                    pass
            self._cv_rx.set(_rx_lbl)
            self._sv_status.set('Starting…')
            self._sv_progress.set('')
            self._sv_eta.set('')
            self._calc_frame.pack()

        def _show_done(self, summary):
            self._calc_frame.pack_forget()
            self._setup_frame.pack_forget()
            self._sv_done.set(summary)
            self._done_frame.pack()

        # --- Info label refresh ---

        def _update_info(self):
            self._lv_folder.set(
                study_folder.name if study_folder else '—'
            )
            if self.rx_file:
                try:
                    with open(self.rx_file) as _fh:
                        _n = sum(1 for _ in _fh) - 1
                    self._lv_rx.set(self.rx_file.name)
                    self._lv_points.set(f'{_n:,}')
                except OSError:
                    self._lv_rx.set(self.rx_file.name)
                    self._lv_points.set('—')
            else:
                self._lv_rx.set('—')
                self._lv_points.set('—')
            self._lv_spacing.set(f'{interval} m')
            _hgt = 'Heights off' if no_clutter else 'Heights on'
            _los = ', Loss on' if clutter_loss else ''
            self._lv_clutter.set(_hgt + _los)
            self._calc_btn.config(
                state='normal' if self.rx_file else 'disabled',
            )

        # --- Button callbacks ---

        def _activate_folder(self, folder):
            """Load folder as the active study and refresh the UI."""
            _save_study_folder_to_conf(folder)
            _reload_transmitter_conf(folder)
            self.rx_file = None
            self.rx_gen_spacing = None
            self.rx_output_name = None
            (folder / 'input').mkdir(parents=True, exist_ok=True)
            (folder / 'output').mkdir(parents=True, exist_ok=True)
            print(f'Study folder: {study_folder.name}')
            self._update_info()

        def _on_change_folder(self):
            _initial = str(study_folder) if study_folder else str(Path.home())
            while True:
                _picker = _DirPicker(
                    self.root,
                    title='Select study folder',
                    initialdir=_initial,
                )
                self.root.wait_window(_picker)
                _sel = _picker.result
                if not _sel:
                    return
                _cand = Path(_sel)
                _found = None
                for _ in range(3):
                    if (_cand / 'transmitter.conf').exists():
                        _found = _cand
                        break
                    _cand = _cand.parent
                if _found is None:
                    messagebox.showerror(
                        'No transmitter.conf',
                        'Directory does not have a transmitter.conf'
                        ' file.\n\nOpen a study directory containing a'
                        ' transmitter.conf file.',
                        parent=self.root,
                    )
                    _initial = str(Path(_sel).parent)
                    continue
                if _found != Path(str(study_folder).rstrip('/')):
                    self._activate_folder(_found)
                break

        def _on_new_folder(self):
            """Create a new study folder with a transmitter.conf template."""
            _parent_path = [
                study_folder.parent if study_folder else Path.home()
            ]

            # --- Single dialog: shows create-in path + name entry ---
            _dlg = tk.Toplevel(self.root)
            _dlg.title('New Study Folder')
            _dlg.resizable(False, False)
            _dlg.transient(self.root)
            _dlg.grab_set()

            _parent_var = tk.StringVar(value=str(_parent_path[0]))

            def _browse_parent():
                _picker = _DirPicker(
                    _dlg,
                    title='Select parent directory',
                    initialdir=_parent_var.get(),
                )
                _dlg.wait_window(_picker)
                if _picker.result:
                    _parent_path[0] = Path(_picker.result)
                    _parent_var.set(_picker.result)

            tk.Label(_dlg, text='Create in:').grid(
                row=0, column=0, padx=(12, 4), pady=(14, 4), sticky='e',
            )
            _par_entry = tk.Entry(
                _dlg, textvariable=_parent_var, width=42, state='readonly',
            )
            _par_entry.grid(row=0, column=1, pady=(14, 4), sticky='w')
            tk.Button(
                _dlg, text='Browse…', command=_browse_parent,
            ).grid(row=0, column=2, padx=(4, 12), pady=(14, 4))

            tk.Label(_dlg, text='Folder name:').grid(
                row=1, column=0, padx=(12, 4), pady=4, sticky='e',
            )
            _name_var = tk.StringVar()
            _name_entry = tk.Entry(_dlg, textvariable=_name_var, width=42)
            _name_entry.grid(
                row=1, column=1, columnspan=2, padx=(0, 12), pady=4,
                sticky='w',
            )
            _name_entry.focus_set()

            _result = [None]

            def _do_create():
                _n = _name_var.get().strip()
                if not _n:
                    messagebox.showerror(
                        'Name required',
                        'Please enter a folder name.',
                        parent=_dlg,
                    )
                    return
                _result[0] = _n
                _dlg.destroy()

            _bf2 = tk.Frame(_dlg)
            _bf2.grid(row=2, column=0, columnspan=3, pady=(8, 12))
            tk.Button(
                _bf2, text='Create', width=10, command=_do_create,
            ).pack(side='left', padx=6)
            tk.Button(
                _bf2, text='Cancel', width=10, command=_dlg.destroy,
            ).pack(side='left', padx=6)
            _dlg.bind('<Return>', lambda _e: _do_create())
            _dlg.after(50, _dlg.lift)
            _dlg.after(50, _dlg.focus_force)

            self.root.wait_window(_dlg)
            if _result[0] is None:
                return

            _new_folder = _parent_path[0] / _result[0]
            try:
                _new_folder.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                messagebox.showerror(
                    'Folder exists',
                    f'"{_new_folder}" already exists.\n'
                    'Choose a different name.',
                    parent=self.root,
                )
                return
            (_new_folder / 'input').mkdir()
            (_new_folder / 'output').mkdir()

            # --- Write transmitter.conf template ---
            _tmpl = _new_folder / 'transmitter.conf'
            _tmpl.write_text(
                '[transmitter]\n'
                '# Transmitter site location: longitude,latitude'
                ' (decimal degrees, WGS-84)\n'
                'site_lon_lat = -118.0000,34.0000\n'
                '\n'
                '# Carrier frequency in GHz\n'
                'frequency_ghz = 0.698\n'
                '\n'
                '# Effective radiated power in kilowatts\n'
                'erp_kw = 1000.0\n'
                '\n'
                '# Transmitter antenna height above ground level in metres\n'
                'antenna_height_agl_m = 100.0\n'
                '\n'
                '# Antenna tilt heading (degrees true; 0 = North)\n'
                'antenna_tilt_heading_deg = 0.0\n'
                '\n'
                '# Antenna mechanical tilt downward from horizontal (degrees)\n'
                'antenna_tilt_down_deg = 0.0\n'
                '\n'
                '# Polarisation: 1 = horizontal, 2 = vertical\n'
                'polarisation = 1\n'
                '\n'
                '# P.1812 time percentage (1-50)\n'
                'time_percentage = 50\n'
                '\n'
                '# P.1812 climatic zone (1-6; 4 = temperate)\n'
                'climatic_zone = 4\n'
                '\n'
                '# Location percentage\n'
                'location_percentage = 50\n'
                '\n'
                '# Location variability standard deviation (dB)\n'
                'location_variability_db = 5.5\n'
                '\n'
                '# Terrain profile sample interval in metres\n'
                'path_interval_m = 100\n'
                '\n'
                '# Disable clutter heights: yes or no\n'
                'run_without_clutter = yes\n'
                '\n'
                '# Apply clutter loss model: yes or no\n'
                'run_clutter_loss = no\n'
                '\n'
                '# Write a GeoPackage output file: yes or no\n'
                'output_gpkg = yes\n'
            )

            # --- Show info dialog with path and Close button ---
            _info = tk.Toplevel(self.root)
            _info.title('Study Folder Created')
            _info.resizable(False, False)
            _info.transient(self.root)
            _info.grab_set()

            tk.Label(
                _info,
                text='New study folder created.',
                font=('', 10, 'bold'),
            ).pack(padx=16, pady=(14, 4))
            tk.Label(
                _info,
                text=(
                    'Edit transmitter.conf before running the study.\n'
                    'The template is at:'
                ),
                justify='left',
            ).pack(padx=16, pady=(0, 4))

            _path_var = tk.StringVar(value=str(_tmpl))
            _path_entry = tk.Entry(
                _info, textvariable=_path_var,
                width=60, state='readonly',
            )
            _path_entry.pack(padx=16, pady=(0, 10))
            _path_entry.xview_moveto(1.0)

            def _close_info():
                _info.destroy()
                # Open the new folder in the system file manager
                try:
                    import subprocess
                    subprocess.Popen(['xdg-open', str(_new_folder)])
                except OSError:
                    pass

            tk.Button(
                _info, text='Close', width=12, command=_close_info,
            ).pack(pady=(0, 14))
            _info.bind('<Return>', lambda _e: _close_info())
            _info.after(50, _info.lift)
            _info.after(50, _info.focus_force)
            self.root.wait_window(_info)

        def _on_change_locations(self):
            _input_dir = study_folder / 'input'
            _output_dir = study_folder / 'output'
            _input_dir.mkdir(exist_ok=True)
            _output_dir.mkdir(exist_ok=True)

            _choice = [None]
            _done = tk.BooleanVar(self.root, value=False)
            _dlg = tk.Toplevel(self.root)
            _dlg.title('Study Locations')
            _dlg.resizable(False, False)
            _dlg.transient(self.root)

            tk.Label(
                _dlg, text='Select receive locations or output study file:',
            ).grid(
                row=0, column=0, columnspan=3, padx=16, pady=(14, 6),
            )
            _bf1 = tk.Frame(_dlg)
            _bf1.grid(row=1, column=0, columnspan=3, padx=16, pady=(0, 4))
            _bf2 = tk.Frame(_dlg)
            _bf2.grid(row=2, column=0, columnspan=3, padx=16, pady=(0, 14))

            def _do(c):
                _choice[0] = c
                _done.set(True)

            tk.Button(
                _bf1, text='Load receive locations', width=20,
                command=lambda: _do('load'),
            ).pack(side='left', padx=4)
            tk.Button(
                _bf1, text='Load output study', width=18,
                command=lambda: _do('load_output'),
            ).pack(side='left', padx=4)
            tk.Button(
                _bf2, text='Generate new', width=16,
                command=lambda: _do('generate'),
            ).pack(side='left', padx=4)
            tk.Button(
                _bf2, text='Census Blocks', width=16,
                command=lambda: _do('census'),
            ).pack(side='left', padx=4)
            tk.Button(
                _bf2, text='Settings', width=12,
                command=self._on_settings,
            ).pack(side='left', padx=4)

            _dlg.protocol('WM_DELETE_WINDOW', lambda: _done.set(True))
            _dlg.grab_set()
            _dlg.after(50, _dlg.lift)
            _dlg.after(50, _dlg.focus_force)
            self.root.wait_variable(_done)
            _dlg.destroy()

            if _choice[0] is None:
                return

            if _choice[0] == 'load':
                while True:
                    _fp = _FilePicker(
                        self.root,
                        title='Select receive locations CSV',
                        initialdir=str(_input_dir),
                        filetypes=[('CSV files', '*.csv')],
                    )
                    self.root.wait_window(_fp)
                    _picked = _fp.result
                    if not _picked:
                        return
                    if _validate_rx_csv(_picked):
                        self.rx_file = Path(_picked)
                        self.rx_gen_spacing = None
                        self.rx_output_name = None
                        break
                    messagebox.showerror(
                        'Invalid file',
                        f'The selected file is missing required columns:\n'
                        f'{", ".join(sorted(_RX_REQUIRED))}\n\n'
                        'Please choose another file.',
                        parent=self.root,
                    )
            elif _choice[0] == 'load_output':
                _out_req = _RX_REQUIRED | {
                    'field_strength_dBuV_m', 'pattern_azimuth_deg',
                    'pattern_elevation_deg',
                }
                while True:
                    _fp = _FilePicker(
                        self.root,
                        title='Select output study CSV',
                        initialdir=str(_output_dir),
                        filetypes=[('CSV files', '*.csv')],
                    )
                    self.root.wait_window(_fp)
                    _picked = _fp.result
                    if not _picked:
                        return
                    _hdr = pd.read_csv(_picked, nrows=0).columns.tolist()
                    _missing = _out_req - set(_hdr)
                    if not _missing:
                        break
                    messagebox.showerror(
                        'Invalid output file',
                        f'The selected file is missing required columns:\n'
                        f'{", ".join(sorted(_missing))}\n\n'
                        'Please choose a valid output study CSV.',
                        parent=self.root,
                    )
                _default_name = Path(_picked).stem + '_reapply'
                _new_name = simpledialog.askstring(
                    'Output filename',
                    'Filename stem for the new output CSV\n'
                    '(saved in the output folder):',
                    initialvalue=_default_name,
                    parent=self.root,
                )
                if not _new_name:
                    return
                _new_name = _new_name.strip()
                if _new_name.lower().endswith('.csv'):
                    _new_name = _new_name[:-4]
                self.rx_file = Path(_picked)
                self.rx_gen_spacing = None
                self.rx_output_name = _new_name
            elif _choice[0] == 'census':
                _out_path = self._create_census_locations(_input_dir)
                if _out_path is None:
                    return
                self.rx_file = _out_path
                self.rx_gen_spacing = None
                self.rx_output_name = None
            else:
                _fname_in = simpledialog.askstring(
                    'Output filename',
                    'Filename for the new receive locations CSV\n'
                    '(saved in the input folder):',
                    initialvalue='receive_locations.csv',
                    parent=self.root,
                )
                if not _fname_in:
                    return
                _fname = _fname_in.strip()
                if not _fname.lower().endswith('.csv'):
                    _fname += '.csv'

                while True:
                    _r_in = simpledialog.askstring(
                        'Study radius',
                        f'Study radius in km (default {_DEF_R}):',
                        initialvalue=str(_DEF_R),
                        parent=self.root,
                    )
                    if _r_in is None:
                        return
                    _s_in = simpledialog.askstring(
                        'Point spacing',
                        f'Point spacing in meters (default {_DEF_S}):',
                        initialvalue=str(_DEF_S),
                        parent=self.root,
                    )
                    if _s_in is None:
                        return
                    try:
                        _radius = (
                            float(_r_in) if _r_in.strip()
                            else float(_DEF_R)
                        )
                        _spacing = (
                            float(_s_in) if _s_in.strip()
                            else float(_DEF_S)
                        )
                    except ValueError:
                        messagebox.showerror(
                            'Invalid input',
                            'Please enter numeric values.',
                            parent=self.root,
                        )
                        continue
                    _n_est = int(
                        math.pi * (_radius * 1000 / _spacing) ** 2
                    )
                    if _n_est > 100_000 and messagebox.askyesno(
                        'Large study',
                        f'Estimated {_n_est:,} locations — this may'
                        ' take a long time.\n\nRevise radius or spacing?',
                        parent=self.root,
                    ):
                        continue
                    break

                _height = simpledialog.askfloat(
                    'Receive height',
                    'Receive antenna height above ground in meters'
                    f' (default {_DEF_H}):',
                    initialvalue=_DEF_H, minvalue=0.1, parent=self.root,
                )
                if _height is None:
                    return

                _out_path = _input_dir / _fname
                try:
                    write_receive_locations(
                        point_spacing=_spacing,
                        study_radius_km=_radius,
                        output_path=_out_path,
                        receive_height_m=_height,
                    )
                except ValueError as _e:
                    messagebox.showerror(
                        'Missing transmitter data',
                        str(_e),
                        parent=self.root,
                    )
                    return
                self.rx_file = _out_path
                self.rx_gen_spacing = _spacing
                self.rx_output_name = None

            self._update_info()

        def _create_census_locations(self, input_dir):
            """Ask for name, radius and height; write a block CSV.

            Returns the new file's path, or None if nothing was written.
            """
            if not population_file().is_file():
                messagebox.showerror(
                    'Population data not found',
                    f'Expected the population file at:\n{population_file()}',
                    parent=self.root,
                )
                return None

            _fname = simpledialog.askstring(
                'Output filename',
                'Filename for the census block locations CSV\n'
                '(saved in the input folder):',
                initialvalue='pop_locations',
                parent=self.root,
            )
            if not _fname or not _fname.strip():
                return None
            _fname = _fname.strip()
            if not _fname.lower().endswith('.csv'):
                _fname += '.csv'

            _radius = simpledialog.askfloat(
                'Study radius',
                f'Study radius in km (default {_DEF_R}):',
                initialvalue=_DEF_R, minvalue=0.1, parent=self.root,
            )
            if _radius is None:
                return None
            _height = simpledialog.askfloat(
                'Receive height',
                'Receive antenna height above ground in meters'
                f' (default {_DEF_H}):',
                initialvalue=_DEF_H, minvalue=0.1, parent=self.root,
            )
            if _height is None:
                return None

            try:
                _site = _read_site_lonlat()
                self.root.config(cursor='watch')
                self.root.update()
                _blocks = load_census_blocks(_site, _radius, _height)
            except (OSError, KeyError, ValueError) as _e:
                messagebox.showerror(
                    'Census blocks', str(_e), parent=self.root,
                )
                return None
            finally:
                self.root.config(cursor='')

            if _blocks.empty:
                messagebox.showerror(
                    'Census blocks',
                    f'No census blocks within {_radius:g} km.',
                    parent=self.root,
                )
                return None
            if len(_blocks) > 100_000 and not messagebox.askyesno(
                'Large study',
                f'{len(_blocks):,} locations — this may take a long'
                ' time.\n\nContinue?',
                parent=self.root,
            ):
                return None

            _out_path = input_dir / _fname
            _blocks.to_csv(_out_path, index=False)
            print(f'Wrote {len(_blocks):,} census blocks to {_out_path}')
            return _out_path

        def _on_settings(self):
            """Edit run_without_clutter and path_interval_m."""
            if not _transmitter_conf_ok:
                messagebox.showwarning(
                    'No study loaded',
                    'Open a study folder before changing settings.',
                    parent=self.root,
                )
                return
            _conf_path = study_folder / 'transmitter.conf'
            _orig_clutter = (
                _cfg['transmitter'].get('run_without_clutter', 'yes').strip()
            )
            _orig_clutter_loss = (
                _cfg['transmitter'].get('run_clutter_loss', 'no').strip()
            )
            _orig_interval = (
                _cfg['transmitter'].get('path_interval_m', '100').strip()
            )
            _orig_gpkg = (
                _cfg['transmitter'].get('output_gpkg', 'no').strip()
            )

            _sdlg = tk.Toplevel(self.root)
            _sdlg.title('Settings')
            _sdlg.resizable(False, False)
            _sdlg.transient(self.root)

            # Checked = clutter heights ON (run_without_clutter = no).
            _clutter_var = tk.BooleanVar(
                value=_orig_clutter.lower() == 'no'
            )
            _clutter_loss_var = tk.BooleanVar(
                value=_orig_clutter_loss.lower() == 'yes'
            )
            _gpkg_var = tk.BooleanVar(
                value=_orig_gpkg.lower() == 'yes'
            )
            _interval_var = tk.StringVar(value=_orig_interval)
            _pad = {'padx': 12, 'pady': 5}

            tk.Checkbutton(
                _sdlg, text='Run with clutter heights',
                variable=_clutter_var,
            ).grid(row=0, column=0, columnspan=2, sticky='w', **_pad)
            tk.Checkbutton(
                _sdlg, text='Run with clutter loss',
                variable=_clutter_loss_var,
            ).grid(row=1, column=0, columnspan=2, sticky='w', **_pad)
            tk.Checkbutton(
                _sdlg, text='Create GeoPackage output',
                variable=_gpkg_var,
            ).grid(row=2, column=0, columnspan=2, sticky='w', **_pad)
            tk.Label(
                _sdlg, text='Path profile sampling interval (m):',
            ).grid(row=3, column=0, sticky='e', **_pad)
            tk.Entry(
                _sdlg, textvariable=_interval_var, width=8,
            ).grid(row=3, column=1, sticky='w', **_pad)

            def _save():
                global no_clutter, clutter_loss, output_gpkg, interval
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
                # Checked = heights ON → run_without_clutter = no.
                _new_clutter = 'no' if _clutter_var.get() else 'yes'
                _new_cl_loss = 'yes' if _clutter_loss_var.get() else 'no'
                _new_gpkg = 'yes' if _gpkg_var.get() else 'no'
                _lines = _conf_path.read_text().splitlines()
                _out_lines = []
                _cf = _clf = _gf = _ivf = False
                for _ln in _lines:
                    _s = _ln.strip()
                    if _s.startswith('run_without_clutter') and '=' in _s:
                        _out_lines.append(
                            f'run_without_clutter = {_new_clutter}'
                        )
                        _cf = True
                    elif _s.startswith('run_clutter_loss') and '=' in _s:
                        _out_lines.append(
                            f'run_clutter_loss = {_new_cl_loss}'
                        )
                        _clf = True
                    elif _s.startswith('output_gpkg') and '=' in _s:
                        _out_lines.append(f'output_gpkg = {_new_gpkg}')
                        _gf = True
                    elif _s.startswith('path_interval_m') and '=' in _s:
                        _out_lines.append(f'path_interval_m = {_new_iv}')
                        _ivf = True
                    else:
                        _out_lines.append(_ln)
                if not _cf:
                    _out_lines.append(
                        f'run_without_clutter = {_new_clutter}'
                    )
                if not _clf:
                    _out_lines.append(
                        f'run_clutter_loss = {_new_cl_loss}'
                    )
                if not _gf:
                    _out_lines.append(f'output_gpkg = {_new_gpkg}')
                if not _ivf:
                    _out_lines.append(f'path_interval_m = {_new_iv}')
                _conf_path.write_text('\n'.join(_out_lines) + '\n')
                _cfg.read(_conf_path)
                no_clutter = _new_clutter == 'yes'
                clutter_loss = _new_cl_loss == 'yes'
                output_gpkg = _new_gpkg == 'yes'
                interval = _int_val
                _sdlg.destroy()

            _sbf = tk.Frame(_sdlg)
            _sbf.grid(row=4, column=0, columnspan=2, pady=(4, 12))
            tk.Button(
                _sbf, text='Save', width=8, command=_save,
            ).pack(side='left', padx=6)
            tk.Button(
                _sbf, text='Cancel', width=8, command=_sdlg.destroy,
            ).pack(side='left', padx=6)

            _sdlg.grab_set()
            _sdlg.after(50, _sdlg.lift)
            _sdlg.after(50, _sdlg.focus_force)
            self.root.wait_window(_sdlg)
            self._update_info()

        def _on_calculate(self):
            self._show_calc()
            self._pq = queue.Queue()
            self._calc_thread = threading.Thread(
                target=self._calc_thread_fn, daemon=True,
            )
            self._calc_thread.start()
            self.root.after(200, self._poll_progress)

        def _calc_thread_fn(self):
            _run_calculation(
                self.rx_file, self.rx_gen_spacing, self._pq,
                output_name=self.rx_output_name,
            )

        def _poll_progress(self):
            try:
                while True:
                    msg = self._pq.get_nowait()
                    kind = msg[0]
                    if kind == 'status':
                        self._sv_status.set(msg[1])
                    elif kind == 'progress':
                        self._sv_progress.set(msg[1])
                        self._sv_eta.set(msg[2])
                    elif kind == 'done':
                        self._show_done(msg[1])
                        return
                    elif kind == 'error':
                        messagebox.showerror(
                            'Calculation Error', msg[1],
                            parent=self.root,
                        )
                        self._show_setup()
                        return
            except queue.Empty:
                pass
            self.root.after(200, self._poll_progress)

        def _on_new_study(self):
            self.rx_file = None
            self.rx_gen_spacing = None
            self.rx_output_name = None
            self._show_setup()
            self.root.after(100, self._on_change_folder)

        # --- Menu callbacks ---

        def _on_fcc_csv(self):
            """Open an FCC facility CSV, validate its format, report result."""
            try:
                from P1812CovCalc.fcc_facility import (
                    apply_fcc_to_transmitter_conf,
                    check_fcc_facility_csv,
                    extract_azimuth_pattern,
                    extract_elevation_pattern,
                    study_folder_name,
                )
            except ImportError:
                from fcc_facility import (
                    apply_fcc_to_transmitter_conf,
                    check_fcc_facility_csv,
                    extract_azimuth_pattern,
                    extract_elevation_pattern,
                    study_folder_name,
                )

            _dlg = tk.Toplevel(self.root)
            _dlg.title('Create from FCC Facility CSV')
            _dlg.resizable(False, False)
            _dlg.transient(self.root)
            _dlg.grab_set()

            _status = tk.StringVar(value='Select an FCC facility CSV file.')
            tk.Label(
                _dlg, textvariable=_status,
                width=52, anchor='w', justify='left', wraplength=380,
            ).pack(padx=16, pady=(14, 4))

            _btn_frame = tk.Frame(_dlg)
            _btn_frame.pack(padx=16, pady=(4, 12))

            _fcc_data = [None]   # holds the loaded row
            _csv_path = [None]  # holds the path to the loaded CSV file

            _create_btn = tk.Button(
                _btn_frame, text='Create Study Folder…',
                width=20, state='disabled',
            )

            def _browse():
                _picker = _FilePicker(
                    _dlg,
                    title='Select FCC facility CSV file',
                    initialdir=str(study_folder) if study_folder else None,
                    filetypes=[('CSV files', '*.csv')],
                )
                _dlg.wait_window(_picker)
                _raw = _picker.result
                if not _raw:
                    return
                _ok, _msg, _fcc = check_fcc_facility_csv(Path(_raw))
                _status.set(_msg)
                _fcc_data[0] = _fcc if _ok and _fcc else None
                _csv_path[0] = _raw if (_ok and _fcc) else None
                _create_btn.config(
                    state='normal' if _fcc_data[0] else 'disabled',
                )

            def _create_folder():
                _fcc = _fcc_data[0]
                if _fcc is None:
                    return
                _callsign = _fcc[0]
                _file_num = _fcc[4] if len(_fcc) > 4 else ''
                _fname = study_folder_name(_callsign, _file_num)
                _parent_default = (
                    str(study_folder.parent)
                    if study_folder else str(Path.home())
                )
                _dp = _DirPicker(
                    _dlg,
                    title='Select parent directory for new study folder',
                    initialdir=_parent_default,
                )
                _dlg.wait_window(_dp)
                _parent_raw = _dp.result
                if not _parent_raw:
                    return
                _new_folder = Path(_parent_raw) / _fname
                if _new_folder.exists():
                    _n = 2
                    while (Path(_parent_raw) / f'{_fname}_({_n})').exists():
                        _n += 1
                    _suggested = f'{_fname}_({_n})'
                    _edited = simpledialog.askstring(
                        'Folder exists',
                        f'"{_fname}" already exists.\n\n'
                        'Enter a new folder name:',
                        initialvalue=_suggested,
                        parent=_dlg,
                    )
                    if not _edited or not _edited.strip():
                        return
                    _fname = _edited.strip()
                    _new_folder = Path(_parent_raw) / _fname
                try:
                    _new_folder.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    messagebox.showerror(
                        'Folder exists',
                        f'"{_new_folder.name}" already exists.',
                        parent=_dlg,
                    )
                    return
                (_new_folder / 'input').mkdir()
                (_new_folder / 'output').mkdir()

                # Write transmitter.conf template then overwrite with FCC data.
                _tmpl = _new_folder / 'transmitter.conf'
                _tmpl.write_text(
                    '[transmitter]\n'
                    '# Transmitter site location: longitude,latitude'
                    ' (decimal degrees, WGS-84)\n'
                    'site_lon_lat = -118.0000,34.0000\n'
                    '\n'
                    '# Carrier frequency in GHz\n'
                    'frequency_ghz = 0.698\n'
                    '\n'
                    '# Effective radiated power in kilowatts\n'
                    'erp_kw = 1000.0\n'
                    '\n'
                    '# Transmitter antenna height above ground level'
                    ' in metres\n'
                    'antenna_height_agl_m = 100.0\n'
                    '\n'
                    '# Antenna tilt heading (degrees true; 0 = North)\n'
                    'antenna_tilt_heading_deg = 0.0\n'
                    '\n'
                    '# Antenna mechanical tilt downward from horizontal'
                    ' (degrees)\n'
                    'antenna_tilt_down_deg = 0.0\n'
                    '\n'
                    '# Polarisation: 1 = horizontal, 2 = vertical\n'
                    'polarisation = 1\n'
                    '\n'
                    '# P.1812 time percentage (1-50)\n'
                    'time_percentage = 50\n'
                    '\n'
                    '# P.1812 climatic zone (1-6; 4 = temperate)\n'
                    'climatic_zone = 4\n'
                    '\n'
                    '# Location percentage\n'
                    'location_percentage = 50\n'
                    '\n'
                    '# Location variability standard deviation (dB)\n'
                    'location_variability_db = 5.5\n'
                    '\n'
                    '# Terrain profile sample interval in metres\n'
                    'path_interval_m = 100\n'
                    '\n'
                    '# Disable clutter heights: yes or no\n'
                    'run_without_clutter = yes\n'
                    '\n'
                    '# Apply clutter loss model: yes or no\n'
                    'run_clutter_loss = no\n'
                    '\n'
                    '# Write a GeoPackage output file: yes or no\n'
                    'output_gpkg = yes\n',
                    encoding='utf-8',
                )
                _az_pat = None
                _el_pat = None
                if _csv_path[0]:
                    _az_pat = extract_azimuth_pattern(
                        _csv_path[0], _new_folder,
                    )
                    _el_pat = extract_elevation_pattern(
                        _csv_path[0], _new_folder,
                    )
                apply_fcc_to_transmitter_conf(
                    _fcc, _tmpl,
                    dem_folder=tif_dir,
                    azimuth_pattern=_az_pat,
                    elevation_pattern=_el_pat,
                )

                self._activate_folder(_new_folder)
                _dlg.destroy()

            tk.Button(
                _btn_frame, text='Browse…', width=12, command=_browse,
            ).pack(side='left', padx=4)
            _create_btn.config(command=_create_folder)
            _create_btn.pack(side='left', padx=4)
            tk.Button(
                _btn_frame, text='Close', width=10, command=_dlg.destroy,
            ).pack(side='left', padx=4)
            _dlg.after(50, _dlg.lift)
            _dlg.after(50, _dlg.focus_force)
            self.root.wait_window(_dlg)

    _root = tk.Tk()
    _root.withdraw()
    _app = StudyApp(_root)

    def _initial_setup():
        _app._show_setup()

    _root.after(100, _initial_setup)
    _root.mainloop()
