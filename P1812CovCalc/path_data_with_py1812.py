import configparser
import csv
import glob
import math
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
_cfg.read([
    Path(__file__).parent.parent / 'file_paths.conf',
    Path(__file__).parent.parent / 'transmitter.conf',
])
tif_dir = _cfg['paths']['tif_dir']
LU_file = _cfg['paths']['lu_file']
Clutter_height_lookup = _cfg['paths']['clutter_height_lookup']
_lon, _lat = _cfg['transmitter']['site_lon_lat'].split(',')
start_point = (float(_lon), float(_lat))

# Path
with open(Path(__file__).parent.parent / 'receive_locations.csv', newline='') as _f:
    _row = next(csv.DictReader(_f))
end_point = (float(_row['longitude']), float(_row['latitude']))
hrg = float(_row['rcv_ant_hgt'])  # Receive antenna height above ground (m)
interval = 100  # Sampling steps in meters
# Radio-climatic zone (1 - Sea, 3 - Coastal land, 4 - Inland)
climatic_zone = 4

# Facility
f = float(_cfg['transmitter']['frequency_ghz'])
htg = float(_cfg['transmitter']['antenna_height_agl_m'])
pol = 1  # 1 - Horizontal, 2 - Vertical
pL = 50  # Location percentage for which basic transmission loss not exceeded
sigmaL = 5.5  # Location variability - 5.5 dB used for planning broadcasting DTT
Ptx = float(_cfg['transmitter']['erp_kw'])
ant_heading = float(_cfg['transmitter']['antenna_heading_deg'])
ant_tilt = float(_cfg['transmitter']['antenna_tilt_down_deg'])

# Coordinates from start_point & end_point added in execution section

# Percentage of time basic transmission loss not exceeded (less or equal to 50)
p = 50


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
            pattern = str(tif_dir / f'USGS_1_n{tile_lat}w{tile_lon}_*.tif')
            matches = glob.glob(pattern)
            if not matches:
                raise FileNotFoundError(
                    f'No USGS DEM tile found for n{tile_lat}w{tile_lon} in {tif_dir}'
                )
            tiles.extend(sorted(matches))
    return tiles


def extract_elevation_along_path(tif_paths, start_lonlat, end_lonlat, interval_meters):
    """Extracts elevation from one or more GeoTIFFs at regular intervals along a path.

    tif_paths: a single file path or list of paths (multiple tiles are merged).
    Inputs must be in (Longitude, Latitude) decimal degrees format.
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

    print(f"Calculated Path Distance: {total_distance / 1000:.2f} km")
    print(f"Sampling {len(distances)} positions...")

    path_coords = geod.npts(lon1, lat1, lon2, lat2, npts=len(distances) - 2)
    all_lons = [lon1] + [p[0] for p in path_coords] + [lon2]
    all_lats = [lat1] + [p[1] for p in path_coords] + [lat2]

    # 3. Load elevation raster (merge tiles if more than one)
    if len(tif_paths) == 1:
        with rasterio.open(tif_paths[0]) as src:
            elevation_data = src.read(1)
            tif_crs = src.crs
            tif_transform = src.transform
            tif_height, tif_width = src.height, src.width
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

    geo_to_tif = Transformer.from_crs("EPSG:4326", tif_crs, always_xy=True)

    test_x, test_y = geo_to_tif.transform(lon1, lat1)
    test_row, test_col = rowcol(tif_transform, test_x, test_y)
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
            "Distance_KM": round(dist / 1000, 2),
            "Longitude_DD": lon_deg,
            "Latitude_DD": lat_deg,
            "Elevation": val,
        })

    return pd.DataFrame(extracted_data)

# --- Add NLCD data and height ---

def get_land_use(LU_file,path_df):
    with rasterio.open(LU_file) as src:
        raster_data = src.read(1)
        transform = src.transform
        raster_crs = src.crs

        x_native, y_native = warp_transform(
            "EPSG:4326",
            raster_crs,
            path_df["Longitude_DD"].tolist(),
            path_df["Latitude_DD"].tolist()
        )

        row_idx, col_idx = rowcol(transform, x_native, y_native)
        height,width = raster_data.shape
        path_df["Land_Use"] = [
            raster_data[r, c] if 0 <= r < height and 0 <= c < width else None
            for r, c in zip(row_idx, col_idx)
        ]    
    return(path_df)

def get_or_create_nlcd_cache(lu_source, start_lonlat, end_lonlat):
    """Return a cached NLCD crop covering the path, creating it if needed.

    Looks in a 'cache' subdirectory next to lu_source. The cache filename
    follows the USGS tile convention: n{N}w{W}_LC.tif for a single-tile
    path, or n{Nmax}w{Wmax}_to_n{Nmin}w{Wmin}_LC.tif for multi-tile paths.
    If no matching file is found the full NLCD source is cropped to the
    path bounding box (with 0.01-degree padding) using the same WarpedVRT
    method as Crop_NLCD.py.
    """
    lons = [start_lonlat[0], end_lonlat[0]]
    lats = [start_lonlat[1], end_lonlat[1]]

    tile_lats = list(range(math.ceil(min(lats)), math.ceil(max(lats)) + 1))
    tile_lons = list(range(math.ceil(-max(lons)), math.ceil(-min(lons)) + 1))

    if len(tile_lats) == 1 and len(tile_lons) == 1:
        cache_name = f'n{tile_lats[0]}w{tile_lons[0]}_LC.tif'
    else:
        cache_name = (
            f'n{max(tile_lats)}w{max(tile_lons)}'
            f'_to_n{min(tile_lats)}w{min(tile_lons)}_LC.tif'
        )

    cache_dir = Path(lu_source).parent / 'cache'
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / cache_name

    if cache_file.exists():
        print(f'Using cached NLCD: {cache_file.name}')
        return cache_file

    xmin = min(lons) - 0.01
    ymin = min(lats) - 0.01
    xmax = max(lons) + 0.01
    ymax = max(lats) + 0.01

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


if __name__ == "__main__":
    # Execute 
    tif_files = find_tif_tiles(tif_dir, start_point, end_point)
    df_path_elevations = extract_elevation_along_path(tif_files, start_point, end_point, interval)

    # Preview results
    print(df_path_elevations.head(10))

    # Save output
    df_path_elevations.to_csv('path_elevation_profile(USGS).csv', index=False)

    # -------------   Land use data  ----------------

    # Modify to get coordinates from pd.DataFrame(extracted_data)
    Longitude_points = df_path_elevations['Longitude_DD'].to_list() 
    Latitude_points = df_path_elevations['Latitude_DD'].to_list() 

    print("Longitude Points: ",len(Longitude_points))
    print("Latitude Points: ",len(Latitude_points))
    # Get bounding box:  ### Modify to use dataframe
    area_dim = (min(Longitude_points),min(Latitude_points),max(Longitude_points),max(Latitude_points))
    print("Path boundaries: ", area_dim)
    bounds = (math.floor(min(Longitude_points)),math.floor(min(Latitude_points)),\
                math.ceil(max(Longitude_points)),math.ceil(max(Latitude_points)))
    print("Boundary box setting: ",bounds)

    ### Change to pandas.dataframe
    coords = []
    for i in range(len(Latitude_points)):
        coordinates = (Longitude_points[i],Latitude_points[i])
        coords.append(coordinates)

    nlcd_file = get_or_create_nlcd_cache(LU_file, start_point, end_point)
    df_path = get_land_use(nlcd_file, df_path_elevations)
    # print(df_path.head(10))

    df_path = clutter_to_height(Clutter_height_lookup,df_path)
    # print(df_path.head(10))


    # heights = clutter_to_height("/home/dl1/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/NLCD_Clutter_Heights_DL1.txt",clutter)

    # Method to extra area of large Geotiff file for extracting:
    # gdalwarp -te_srs EPSG:4326 -te -118.5 34.0 -118.0 34.5 Annual_NLCD_LndCov_2024_CU_C1V1.tif path.tif

    # Calculate path loss and field strength
    lam_t = start_point[0] # Transmitter longitude (deg)
    phi_t = start_point[1] # Transmitter latitude (deg)
    lam_r = end_point[0] # Receiver longitude (deg)
    phi_r = end_point[1] # Receiver latitude (deg)

    # Arrays to be replaced with dataframe data
    # d = np.array([0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3,3.1,3.2,3.3,3.4,3.5,3.6,3.7,3.8,3.9,4,4.1,4.2,4.3,4.4,4.5,4.6,4.7,4.8,4.9,5,5.1,5.2,5.3,5.4,5.5,5.6,5.7,5.8,5.9,6,6.1,6.2,6.3,6.4,6.5,6.6,6.7,6.8,6.9,7,7.1,7.2,7.3,7.4,7.5,7.6,7.7,7.8,7.9,8,8.1,8.2,8.3,8.4,8.5,8.6,8.7,8.8,8.9,9,9.1,9.2,9.3,9.4,9.5,9.6,9.7,9.8,9.9,10,10.1,10.2,10.3,10.4,10.5,10.6,10.7,10.8,10.9,11,11.1,11.2,11.3,11.4,11.5,11.6,11.7,11.8,11.9,12,12.1,12.2,12.3,12.4,12.5,12.6,12.7,12.8,12.9,13,13.1,13.2,13.3,13.4,13.5,13.6,13.7,13.8,13.9,14,14.1,14.2,14.3,14.4,14.5,14.6,14.7,14.8,14.9,15,15.1,15.2,15.3,15.4,15.5,15.6,15.7,15.8,15.9,16,16.1,16.2,16.3,16.4,16.5,16.6,16.7,16.8,16.9,17,17.1,17.2,17.3,17.4,17.5,17.6,17.7,17.8,17.9,18,18.1,18.2,18.3,18.4,18.5,18.6,18.7,18.8,18.9,19,19.1,19.2,19.3,19.4,19.5,19.6,19.7,19.8,19.9,20,20.1,20.2,20.3,20.4,20.5,20.6,20.7,20.8,20.9,21,21.1,21.2,21.3,21.4,21.5,21.6,21.7,21.8,21.9,22,22.1,22.2,22.3,22.4,22.5,22.6,22.7,22.8,22.9,23,23.1,23.2,23.3,23.4,23.5,23.6,23.7,23.8,23.9,24,24.1,24.2,24.3,24.4,24.5,24.6,24.7,24.8,24.9,25,25.1,25.2,25.3,25.4,25.5,25.6,25.7,25.8,25.9,26,26.1,26.2,26.3,26.4,26.5,26.6,26.66563], dtype='d')
    d = df_path['Distance_KM'].to_numpy(dtype='d')
    # Elevation above sea level (m)
    # h = np.array([1728.0734,1683.1758,1615.4464,1540.383,1477.1376,1472.5707,1427.1406,1394.2166,1330.1102,1260.5648,1223.6079,1227.1165,1241.2396,1232.1891,1177.5558,1179.1204,1132.2385,1079.6635,1000.8868,963.79114,949.8065,915.79266,930.0886,930.667,910.4705,840.1553,799.6536,788.97485,818.4155,827.7322,801.95715,758.6806,739.89624,729.83,790.8779,842.8195,743.4348,676.90845,675.7647,640.5827,634.0305,629.1098,673.33624,746.8637,723.4192,660.7381,569.64825,495.6666,562.252,530.2732,522.81445,453.9356,375.68607,354.49985,366.58453,387.89328,387.35257,385.35535,379.1845,374.75708,368.93982,368.10992,367.5556,364.92868,363.34613,361.90076,360.9092,359.45053,357.05087,354.7852,351.7287,349.04974,347.01334,344.10864,341.42447,338.97095,336.22873,333.54727,328.5153,326.08237,322.1055,319.635,318.24075,313.07187,309.52597,306.45422,303.961,301.0477,297.00296,294.04404,290.60587,287.65805,284.79883,283.9324,284.64853,281.07397,279.45212,278.17798,278.47803,278.58783,276.89062,275.7707,274.5186,274.3333,273.94666,273.19693,272.25897,271.7003,271.06287,270.19516,262.69394,264.32617,265.10516,267.49466,266.5002,262.0231,261.00415,259.794,259.06088,257.9268,256.45877,255.98827,255.60724,246.84499,245.91571,255.42685,253.7595,261.5618,262.74362,262.13037,261.76022,259.5765,255.95659,251.65678,247.50093,233.35481,226.39813,222.75981,220.10994,204.22992,220.46367,231.29121,246.68558,243.49977,243.23627,228.26553,219.12094,253.56918,263.96902,254.11613,228.60907,225.78064,228.96971,213.18767,205.4182,207.81671,200.12329,195.78668,191.11185,188.6285,188.17796,187.11026,185.4633,186.5359,182.18883,184.07347,188.05695,178.823,175.789,173.5768,171.34126,169.987,168.13321,166.79883,165.17706,164.0817,163.22015,161.0272,156.47737,148.93152,145.07397,145.97142,147.49246,151.53676,136.80078,134.88785,131.97987,129.36221,127.63652,125.171455,127.37655,127.84734,128.29378,127.411835,126.04928,124.97668,124.28036,123.41487,122.1786,121.13837,120.39525,119.19323,118.48831,117.694916,116.780334,115.7499,114.26023,113.674835,112.91946,110.17863,105.25164,101.62003,107.376785,111.15828,111.34385,107.104454,102.51086,105.58501,101.96624,101.74245,99.458786,89.53539,96.06172,105.12202,120.105774,153.9103,147.89778,130.4678,118.64596,130.30148,149.97548,156.09438,132.98457,111.83511,109.55412,105.611435,101.31499,99.77157,99.50098,100.82566,100.20424,99.47432,99.0256,101.312515,119.46503,119.727196,116.75888,108.47257,115.304405,112.35346,119.73081,123.52141,123.43601,123.46853,121.28952,116.4102,114.86955,111.24399,113.040405,113.52165,112.44751,101.44643,91.58374,85.07628,83.84198,83.35305,81.92016,81.49595], dtype='d')
    h = df_path['Elevation'].to_numpy(dtype='d')
    # Clutter heights (m) calculated from land-use database
    # R = np.array([0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0, 0, 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0, 0, 10, 3, 10, 10, 10, 0, 10, 10, 10, 10, 0, 10, 10, 10, 10, 10, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 12, 2, 2, 2, 2, 2, 12, 12, 2, 12, 12, 12, 12, 12, 12, 12, 2, 2, 2, 2, 2, 2, 2, 2, 12, 12, 2, 2, 12, 2, 12, 2, 20, 12, 2, 12, 12, 12, 20, 2, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 20, 12, 12, 12, 20, 20, 20, 20, 20, 20, 20, 12, 12, 12, 12, 2, 12, 12, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 12, 2, 2, 2, 2, 12, 12, 12, 12, 2, 12, 2, 12, 20, 20, 12, 20, 20, 12, 12, 2, 2, 12, 20, 20, 20, 12, 12, 12, 12, 12, 12, 20, 12, 12, 12, 12, 12, 12, 12, 12, 12, 2, 2, 12, 12, 12, 12, 12, 20, 20, 20, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 20, 12, 12, 12, 12, 12, 12, 12, 20, 20, 20, 20, 12, 2, 2, 2, 2, 12, 12, 2, 2, 2, 2, 12, 20, 12, 20, 20, 20, 20, 20, 20, 12, 20, 12, 20, 12, 12, 12, 12, 20, 20, 20, 20, 20, 20, 20, 12, 2, 12, 12, 12, 20, 2, 20, 20, 20, 0], dtype='d')
    R = df_path['Clutter_Height'].to_numpy(dtype='d')
    # Radio-climatic zone (1 - Sea, 3 - Coastal land, 4 - Inland)
    array_length = len(df_path)
    # zone = np.array([4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4], dtype=int)
    zone = np.full(array_length, climatic_zone, dtype='d')




    Lb, Ep = P1812.bt_loss(
        f, p, d, h, R, zone, htg, hrg, pol, phi_t, phi_r,
        lam_t, lam_r, pL=pL, sigmaL=sigmaL, Ptx=Ptx,
    )

    # Import inside the execution block to avoid circular import at module level
    try:
        from P1812CovCalc.az_el_to_rx import analyze_rf_profile
    except ImportError:
        from az_el_to_rx import analyze_rf_profile

    _az_coords = list(zip(
        df_path_elevations['Latitude_DD'],
        df_path_elevations['Longitude_DD'],
    ))
    _az_elevations = df_path_elevations['Elevation'].tolist()
    _az_elevations[0] += htg
    _az_elevations[-1] += hrg
    az_el = analyze_rf_profile(_az_coords, _az_elevations)

    try:
        from P1812CovCalc.tilted_antenna import get_tilted_field_cubic
    except ImportError:
        from tilted_antenna import get_tilted_field_cubic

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
        pattern_az, pattern_el, ant_heading, ant_tilt,
    )

    print('Path from:', start_point, 'to', end_point)
    print(f'  Predicted path loss:       {Lb:.2f} dB')
    print(f'  Predicted field strength:  {Ep:.2f} dBuV/m')
    print(f'  Azimuth to receive site:   {az_el["end_azimuth_deg"]:.2f}°')
    print(f'  Elevation to receive site: {az_el["end_elevation_angle_deg"]:.4f}°')
    print(f'  Pattern evaluated toward:  {pattern_target}')
    print(f'    Azimuth:  {pattern_az:.2f}°')
    print(f'    Elevation:{pattern_el:.4f}°')
    print(f'  Azimuth pattern field:     {rel_field["azimuth"]:.6f}')
    print(f'  Elevation pattern field:   {rel_field["elevation"]:.6f}')
    print(f'  Relative field strength:   {rel_field["combined"]:.6f}')
    if not az_el['is_end_point_controlling']:
        print('  Path obstructed:')
        print(f'    First obstruction:  {az_el["first_obstruction_distance_km"]:.2f} km')
        print(f'    Controlling point:  {az_el["controlling_distance_km"]:.4f} km')
        print(f'    Controlling azimuth:{az_el["controlling_azimuth_deg"]:.2f}°')
        print(f'    Required max angle: {az_el["max_elevation_angle_deg"]:.4f}°')

