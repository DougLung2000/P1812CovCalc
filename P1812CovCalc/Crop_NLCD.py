import rasterio
from rasterio.enums import Resampling
import rasterio.shutil
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform

# Bounding box in EPSG:4326: (min_lon, min_lat, max_lon, max_lat)
xmin, ymin, xmax, ymax = -119.01, 33.99, -117.99, 35.01
dst_crs = "EPSG:4326"

# Build the filename
output_filename = f"n{round(ymax)}w{round(-xmin)}_LC.tif"

with rasterio.open("Annual_NLCD_LndCov_2024_CU_C1V1.tif") as src:
    # 1. Calculate the equivalent degree resolution from the source 30m grid
    default_transform, _, _ = calculate_default_transform(
        src.crs, dst_crs, src.width, src.height, *src.bounds
    )
    res_x = default_transform.a
    res_y = -default_transform.e

    # 2. Compute exact pixel dimensions for your target bounding box
    dst_width = max(int(round((xmax - xmin) / res_x)), 1)
    dst_height = max(int(round((ymax - ymin) / res_y)), 1)
    dst_transform = from_bounds(xmin, ymin, xmax, ymax, dst_width, dst_height)

    # 3. Virtually warp and crop on the fly using nearest-neighbor resampling
    vrt_options = {
        "crs": dst_crs,
        "transform": dst_transform,
        "width": dst_width,
        "height": dst_height,
        "resampling": Resampling.nearest,  # Preserves discrete NLCD class codes
    }

    with WarpedVRT(src, **vrt_options) as vrt:
        rasterio.shutil.copy(
            vrt, output_filename, driver="GTiff", COMPRESS="LZW"
        )
