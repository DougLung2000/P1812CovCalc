import csv
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
import rasterio
from rasterio.transform import rowcol
from shapely.geometry import LineString
from rasterio.warp import transform as warp_transform
import math
from Py1812 import P1812

# --- Configuration ---
tif_file = '/home/dl/RF/Topo/USGS 1-sec DEM GeoTiff/USGS_1_n35w119_20250916.tif'
#LU_file = "/home/dl1/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
LU_file = "/home/dl/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/path.tif"
Clutter_height_lookup = "/home/dl/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/NLCD_Clutter_Heights_DL1.txt"

# Path
start_point = (-118.065278, 34.225556)  # KNBC Tower Longitude, Latitude
end_point = (-118.259233, 34.047291)    # Bloc Mall Downtown LA Longitude, Latitude
interval = 100  # Sampling steps in meters
# Radio-climatic zone (1 - Sea, 3 - Coastal land, 4 - Inland)
climatic_zone = 4

# Facility
# Frequency in GHz
f = 0.605
htg = 160 # Transmit antenna height above ground (m)
hrg = 4.3 # Receive antenna height above ground (m)
pol = 1 # 1 - Horizontal, 2 - Vertical)
pL =  50 # Location percentage for which basic transmission loss not exceeded
sigmaL = 5.5 # Location variability - 5.5 dB used for planning broadcasting DTT
Ptx = 1000 # Transmit ERP (kW)

# Coordinates from start_point & end_point added in execution section

# Percentage of time basic transmission loss not exceeded (less or equal to 50)
p = 50


def extract_elevation_along_path(
    tif_path, start_lonlat, end_lonlat, interval_meters):

    """Extracts elevation from a GeoTIFF at regular meter intervals along a path.

    Inputs must be in (Longitude, Latitude) decimal degrees format.
    """
    # 1. Setup Geod for highly accurate ellipsoidal distance (WGS84)
    geod = Geod(ellps="WGS84")

    lon1, lat1 = start_lonlat[0], start_lonlat[1]
    lon2, lat2 = end_lonlat[0], end_lonlat[1]

    # Calculate true forward azimuth, back azimuth, and ellipsoidal distance
    _, _, total_distance = geod.inv(lon1, lat1, lon2, lat2)

    # 2. Generate regular distance intervals
    distances = np.arange(0, total_distance, interval_meters)
    if len(distances) == 0 or distances[-1] < total_distance:
        distances = np.append(distances, total_distance)

    print(f"Calculated Path Distance: {total_distance / 1000:.2f} km")
    print(f"Sampling {len(distances)} positions...")

    # Calculate the exact lon/lat coordinates for every step along the great circle path
    path_coords = geod.npts(lon1, lat1, lon2, lat2, npts=len(distances) - 2)
    # npts excludes start and end points, so we insert them manually
    all_lons = [lon1] + [p[0] for p in path_coords] + [lon2]
    all_lats = [lat1] + [p[1] for p in path_coords] + [lat2]

    # 3. Read GeoTIFF
    with rasterio.open(tif_path) as src:
        elevation_data = src.read(1)

        # Setup transformer from standard Lat/Lon (EPSG:4326) to your DEM's native projection
        geo_to_tif = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)

        # Debugging step: Check if the first point fits inside the native DEM boundaries
        test_tif_x, test_tif_y = geo_to_tif.transform(lon1, lat1)
        test_row, test_col = src.index(test_tif_x, test_tif_y)

        print(
            f"DEM Image Dimensions: Height={src.height}, Width={src.width}"
        )
        print(f"Mapped Start Pixel -> Row: {test_row}, Col: {test_col}")
        if not (0 <= test_row < src.height and 0 <= test_col < src.width):
            print(
                "⚠️ WARNING: Your coordinates map entirely OUTSIDE the boundaries of this DEM file!\n"
            )

        extracted_data = []

        # 4. Extract data along the route
        for i, dist in enumerate(distances):
            lon_deg = all_lons[i]
            lat_deg = all_lats[i]

            # Map coordinates straight to target DEM projection
            tif_x, tif_y = geo_to_tif.transform(lon_deg, lat_deg)
            row, col = src.index(tif_x, tif_y)

            # Boundary checking
            if 0 <= row < src.height and 0 <= col < src.width:
                val = elevation_data[row, col]
            else:
                val = np.nan

            extracted_data.append({
                "Distance_KM": round(dist/1000, 2),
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
        sampled_values = []
        path_df["Land_Use"] = [
            raster_data[r, c] if 0 <= r < height and 0 <= c < width else None
            for r, c in zip(row_idx, col_idx)
        ]    
    return(path_df)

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
    df_path_elevations = extract_elevation_along_path(tif_file, start_point, end_point, interval)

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

    #LU_file = "/home/dl1/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/Annual_NLCD_LndCov_2024_CU_C1V1.tif"
    LU_file = "/home/dl/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/path.tif"
    Clutter_height_lookup = "/home/dl/RF/Topo/Annual_NLCD_LndCov_2024_CU_C1V1/NLCD_Clutter_Heights_DL1.txt"

    df_path = get_land_use(LU_file,df_path_elevations)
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

    start_point = (-118.065278, 34.225556)  # KNBC Tower Longitude, Latitude
    end_point = (-118.259233, 34.047291)    # Bloc Mall Downtown LA Longitude, Latitude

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




    Lb, Ep = P1812.bt_loss (f, p, d, h, R, zone, htg, hrg, pol, phi_t,  phi_r, \
                           lam_t,  lam_r, pL = pL, sigmaL = sigmaL, Ptx = Ptx)

    print("Path from: ", start_point," to ", end_point, " - Predicted path loss: ", Lb, "Predicted field strength: ", Ep)

