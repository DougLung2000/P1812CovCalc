import configparser
import csv
import math
from pathlib import Path

try:
    from .path_data_with_py1812 import extract_elevation_along_path, find_tif_tiles
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent))
    from P1812CovCalc.path_data_with_py1812 import (
        extract_elevation_along_path,
        find_tif_tiles,
    )

# Need to modify to add antenna heights at each end
# Add tx antenna height to first elevation in list
# Add rx antenna height to last elevation in list

def calculate_rf_bearing(lat1, lon1, lat2, lon2):
    """
    Calculates the initial bearing (azimuth) from point 1 to point 2 in degrees.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    d_lon = lon2 - lon1
    
    y = math.sin(d_lon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    
    bearing = math.degrees(math.atan2(y, x))
    return (bearing + 360) % 360

def calculate_haversine_distance(lat1, lon1, lat2, lon2, earth_radius_m=6371000):
    """
    Calculates the great-circle distance between two points on a sphere.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    
    a = math.sin(d_lat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return earth_radius_m * c

def load_path_from_csv(file_path,tx_hgt,rx_hgt):
    """
    Parses a CSV file containing columns for distance, latitude, longitude, and elevation.
    Returns: Two matching lists (coords, elevations).
    """
    coords = []
    elevations = []
    
    with open(file_path, mode='r', newline='', encoding='utf-8') as f:
        # Detects column names dynamically, ignoring capitalization or whitespace
        reader = csv.DictReader(f)
        headers = {h.strip().lower(): h for h in reader.fieldnames}
        
        # Verify needed fields exist in the CSV mapping
        required_fields = ['distance_km', 'longitude_dd', 'latitude_dd', 'elevation']
        missing = [field for field in required_fields if field not in headers]
        if missing:
            raise ValueError(f"CSV file is missing required columns: {missing}. Found: {reader.fieldnames}")
            
        lat_col = headers['latitude_dd']
        lon_col = headers['longitude_dd']
        ele_col = headers['elevation']
        
        for row in reader:
            try:
                lat = float(row[lat_col])
                lon = float(row[lon_col])
                ele = float(row[ele_col])
                
                coords.append((lat, lon))
                elevations.append(ele)
            except (ValueError, TypeError):
                # Skips empty rows or text headers safely
                continue
    print("elevations[0] = ", elevations[0], " elevations[-1] = ", elevations[-1])
    elevations[0] = elevations[0] + tx_hgt
    elevations[-1] = elevations[-1] + rx_hgt
    print("New start height = ",elevations[0]," New end height = ",elevations[-1])
    return coords, elevations

def analyze_rf_profile(coords, elevations, k=4/3, earth_radius_m=6371000):
    """
    Analyzes an RF path profile using separate coordinate and elevation lists.
    Finds the absolute highest elevation angle, path blockage, and target azimuths.
    """
    if len(coords) != len(elevations) or len(coords) < 2:
        raise ValueError("Coordinates and elevations must match and contain at least 2 points.")
        
    re = earth_radius_m * k
    start_coord = coords[0]
    start_alt = elevations[0]
    
    end_coord = coords[-1]
    end_alt = elevations[-1]
    
    # Pre-calculate distances along the path from the origin using coordinates
    distances = [0.0]
    for i in range(1, len(coords)):
        d = calculate_haversine_distance(start_coord[0], start_coord[1], coords[i][0], coords[i][1], earth_radius_m)
        distances.append(d)
        
    total_distance = distances[-1]
    
    # 1. Calculate ideal baseline to the endpoint
    h_end_adjusted = end_alt - (total_distance**2 / (2 * re))
    delta_h_end = h_end_adjusted - start_alt
    end_elevation_angle = math.degrees(math.atan2(delta_h_end, total_distance))
    end_azimuth = calculate_rf_bearing(start_coord[0], start_coord[1], end_coord[0], end_coord[1])
    
    # 2. Scan all intermediate points to find the absolute maximum elevation angle required
    max_elevation_angle = end_elevation_angle
    controlling_point_idx = len(coords) - 1
    is_obstructed = False
    first_obstruction_idx = None
    first_obstruction_angle = None  # raw angle (positive = above horizon) at first obstruction

    for i in range(1, len(coords)):
        d_i = distances[i]
        h_i = elevations[i]

        # Adjust for curvature and refraction
        h_i_adjusted = h_i - (d_i**2 / (2 * re))

        # Calculate angle to this specific terrain point
        delta_h_i = h_i_adjusted - start_alt
        angle_to_point = math.degrees(math.atan2(delta_h_i, d_i))

        # Calculate the theoretical LOS height to check if it blocks the final destination
        if i < len(coords) - 1:
            los_height_here = start_alt + (delta_h_end / total_distance) * d_i
            if h_i_adjusted > los_height_here:
                is_obstructed = True
                if first_obstruction_idx is None:
                    first_obstruction_idx = i
                    first_obstruction_angle = angle_to_point

        # Track the absolute worst-case (highest) elevation angle required
        if angle_to_point > max_elevation_angle:
            max_elevation_angle = angle_to_point
            controlling_point_idx = i

    # 3. Gather details on the point setting the maximum angle
    controlling_coord = coords[controlling_point_idx]
    controlling_azimuth = calculate_rf_bearing(
        start_coord[0], start_coord[1],
        controlling_coord[0], controlling_coord[1],
    )

    # 4. Gather details on first obstruction point (if any)
    if first_obstruction_idx is not None:
        first_obs_coord = coords[first_obstruction_idx]
        first_obs_azimuth = calculate_rf_bearing(
            start_coord[0], start_coord[1],
            first_obs_coord[0], first_obs_coord[1],
        )
        first_obs_km = distances[first_obstruction_idx] / 1000.0
        first_obs_el_deg = -(first_obstruction_angle)
    else:
        first_obs_azimuth = None
        first_obs_km = None
        first_obs_el_deg = None

    # 5. Invert elevation angles: positive = depression (looking down)
    end_elevation_angle = -(end_elevation_angle)
    max_elevation_angle = -(max_elevation_angle)

    return {
        "is_obstructed": is_obstructed,
        "first_obstruction_distance_km": first_obs_km,
        "first_obstruction_azimuth_deg": first_obs_azimuth,
        "first_obstruction_elevation_angle_deg": first_obs_el_deg,
        "distance_to_end_km": total_distance / 1000.0,
        "end_elevation_angle_deg": end_elevation_angle,
        "end_azimuth_deg": end_azimuth,
        "max_elevation_angle_deg": max_elevation_angle,
        "controlling_azimuth_deg": controlling_azimuth,
        "controlling_distance_km": distances[controlling_point_idx] / 1000.0,
        "is_end_point_controlling": (controlling_point_idx == len(coords) - 1),
    }

if __name__ == "__main__":
    _cfg = configparser.ConfigParser()
    _cfg.read([
        Path(__file__).parent.parent / 'file_paths.conf',
        Path(__file__).parent.parent / 'transmitter.conf',
    ])
    tif_dir = _cfg['paths']['tif_dir']
    tx_hgt = float(_cfg['transmitter']['antenna_height_agl_m'])
    _lon, _lat = _cfg['transmitter']['site_lon_lat'].split(',')
    start_point = (float(_lon), float(_lat))
    with open(Path(__file__).parent.parent / 'receive_locations.csv', newline='') as _f:
        _row = next(csv.DictReader(_f))
    end_point = (float(_row['longitude']), float(_row['latitude']))
    rx_hgt = float(_row['rcv_ant_hgt'])
    interval = 100

    try:
        tif_files = find_tif_tiles(tif_dir, start_point, end_point)
        df = extract_elevation_along_path(tif_files, start_point, end_point, interval)
        coords = list(zip(df['Latitude_DD'], df['Longitude_DD']))
        elevations = df['Elevation'].tolist()
        elevations[0] += tx_hgt
        elevations[-1] += rx_hgt
        res = analyze_rf_profile(coords, elevations)

        print("--- PATH ANALYSIS RESULTS ---")
        print(f"Total Distance to End: {res['distance_to_end_km']:.2f} km")
        print(f"Baseline Endpoint Azimuth: {res['end_azimuth_deg']:.2f}°")
        print(f"Baseline Endpoint Depression Angle: {res['end_elevation_angle_deg']:.4f}°")
        print(f"Physical Path Status: {'[BLOCKED]' if res['is_obstructed'] else '[CLEAR]'}")

        if res['is_obstructed']:
            print(f"First Obstruction Distance: {res['first_obstruction_distance_km']:.2f} km")

        print("\n--- CONTROLLING PROFILE POINT (Highest Required Angle) ---")
        print(f"Absolute Greatest Depression Angle: {res['max_elevation_angle_deg']:.4f}°")
        print(f"Azimuth to Controlling Point: {res['controlling_azimuth_deg']:.2f}°")
        print(f"Distance to Controlling Point: {res['controlling_distance_km']:.2f} km")

        if res['is_end_point_controlling']:
            print("-> The end point is clear and dictates the highest angle.")
        else:
            print("-> WARNING: An intermediate terrain obstacle dictates the highest angle.")

    except Exception as e:  # noqa: BLE001
        print(f"Error handling path data analysis: {e}")
