"""Utilities for importing FCC facility data into P1812CovCalc studies."""

import configparser
import csv
import glob
import math
from pathlib import Path

try:
    from P1812CovCalc._config import pattern_file
except ImportError:
    from _config import pattern_file

DEFAULT_AZ_PATTERN = str(pattern_file('Non_Directional_AZ.csv'))

# TV channel centre frequencies in MHz, indexed as stored in FCC facility data.
_CHANNEL_FREQ_MHZ = [
    57, 63, 69, 79, 85,
    177, 183, 189, 195, 201, 207, 213,
    473, 479, 485, 491, 497, 503, 509, 515, 521, 527, 533,
    539, 545, 551, 557, 563, 569, 575, 581, 587, 593, 599, 605,
]


def extract_azimuth_pattern(csv_path, study_folder):
    """Extract an azimuth pattern from an FCC facility CSV file, if present.

    Looks for a row between $pattern and $end where the second column is "A".
    The pattern name comes from the third column.  Values start in the fourth
    column as semicolon-separated angle;relfield pairs.

    Writes [pattern_name]-AZ.csv to study_folder and returns the full path, or
    None when no azimuth pattern section is found.
    """
    csv_path = Path(csv_path)
    study_folder = Path(study_folder)
    in_pattern = False

    try:
        with open(csv_path, newline='', encoding='utf-8-sig') as fh:
            for row in csv.reader(fh):
                if not row:
                    continue
                first = row[0].strip()
                if first == '$pattern':
                    in_pattern = True
                    continue
                if first == '$end':
                    break
                if not in_pattern:
                    continue
                if len(row) < 4:
                    continue
                if row[1].strip().upper() != 'A':
                    continue
                pat_name = row[2].strip().replace('/', '-')
                az_rows = []
                for cell in row[3:]:
                    cell = cell.strip()
                    if not cell:
                        continue
                    if ';' in cell:
                        angle, field = cell.split(';', 1)
                        az_rows.append([angle.strip(), field.strip()])
                if not az_rows:
                    continue
                out_path = study_folder / f'{pat_name}-AZ.csv'
                with open(out_path, 'w', newline='', encoding='utf-8') as fh2:
                    csv.writer(fh2).writerows(az_rows)
                return str(out_path)
    except OSError:
        return None

    return None


def extract_elevation_pattern(csv_path, study_folder):
    """Extract an elevation pattern from an FCC facility CSV file, if present.

    Looks for a row between $pattern and $end where the second column is "E".
    The pattern name comes from the third column.  Values start in the fourth
    column as semicolon-separated angle;relfield pairs.

    Writes [pattern_name]-EL.csv to study_folder and returns the full path, or
    None when no elevation pattern section is found.
    """
    csv_path = Path(csv_path)
    study_folder = Path(study_folder)
    in_pattern = False

    try:
        with open(csv_path, newline='', encoding='utf-8-sig') as fh:
            for row in csv.reader(fh):
                if not row:
                    continue
                first = row[0].strip()
                if first == '$pattern':
                    in_pattern = True
                    continue
                if first == '$end':
                    break
                if not in_pattern:
                    continue
                if len(row) < 4:
                    continue
                if row[1].strip().upper() != 'E':
                    continue
                pat_name = row[2].strip().replace('/', '-')
                el_rows = []
                for cell in row[3:]:
                    cell = cell.strip()
                    if not cell:
                        continue
                    if ';' in cell:
                        angle, field = cell.split(';', 1)
                        el_rows.append([angle.strip(), field.strip()])
                if not el_rows:
                    continue
                out_path = study_folder / f'{pat_name}-EL.csv'
                with open(out_path, 'w', newline='', encoding='utf-8') as fh2:
                    csv.writer(fh2).writerows(el_rows)
                return str(out_path)
    except OSError:
        return None

    return None


def check_fcc_facility_csv(path):
    """Validate and load the first data row from an FCC facility CSV export.

    The file is considered valid when the first value in the first row
    is either the literal string '$pattern' or begins with one of the
    FCC call-sign prefixes K, N, or W (case-insensitive).

    When valid, scans for the first row whose first column starts with
    K, N, or W and returns it as a list in the third return value.

    Returns (ok: bool, message: str, fcc: list or None).
    """
    path = Path(path)
    try:
        with open(path, newline='', encoding='utf-8-sig') as fh:
            reader = csv.reader(fh)
            first_row = next(reader, [])
            first_val = first_row[0].strip() if first_row else ''
            ok = first_val == '$pattern' or (
                len(first_val) > 0
                and first_val[0].upper() in ('K', 'N', 'W')
            )
            if not ok:
                return False, f'Unable to use data from {path.name}', None

            # Locate the first row whose first column is a call sign.
            fcc = None
            if first_val[0].upper() in ('K', 'N', 'W'):
                fcc = first_row
            else:
                for row in reader:
                    _v = row[0].strip() if row else ''
                    if _v and _v[0].upper() in ('K', 'N', 'W'):
                        fcc = row
                        break

    except OSError as exc:
        return False, f'Could not open file: {exc}', None

    if fcc is None:
        return True, 'File loaded. No data rows found.', None

    callsign = fcc[0]
    file_num = fcc[4] if len(fcc) > 4 else ''
    msg = (
        f'File loaded.\n'
        f'Data found for {callsign},  File number {file_num}'
    )
    return True, msg, fcc


def _get_site_elevation_m(lon, lat, dem_folder):
    """Return terrain elevation in metres at (lon, lat) from a USGS DEM tile.

    Tiles are named USGS_1_n{N}w{W}_*.tif.  Returns None when no matching
    tile is found or rasterio is unavailable.
    """
    try:
        import rasterio
    except ImportError:
        return None

    tile_lat = math.ceil(lat)
    tile_lon = math.ceil(-lon)
    pattern = str(
        Path(dem_folder) / f'USGS_1_n{tile_lat}w{tile_lon:03d}*.tif'
    )
    matches = glob.glob(pattern)
    if not matches:
        return None

    with rasterio.open(min(matches)) as ds:
        vals = list(ds.sample([(lon, lat)]))
    if not vals:
        return None
    elev = float(vals[0][0])
    return None if math.isnan(elev) else elev


def _default_elevation_pattern(service_type, channel_str):
    """Return (path_str, warning_str) for the default elevation pattern file.

    path_str is None when the service type is unsupported (DTS).
    warning_str is non-empty only for the DTS case.
    Full-power services (DT, DTX) use OET69_FP_* files; all others use
    OET69_LP_* files.
    """
    svc = service_type.strip().upper() if service_type else ''
    if svc == 'DTS':
        return (
            None,
            ('FCC file import of DTS facilities is not supported'
             ' in this version.'),
        )

    try:
        ch_num = int(channel_str)
    except (ValueError, TypeError):
        return None, ''

    prefix = 'FP' if svc in ('DT', 'DTX') else 'LP'
    if ch_num < 7:
        band = 'L_VHF'
    elif ch_num <= 13:
        band = 'H_VHF'
    else:
        band = 'UHF'

    # LP does not have a separate L_VHF file; use H_VHF for all VHF.
    if prefix == 'LP' and band == 'L_VHF':
        band = 'H_VHF'

    fname = f'OET69_{prefix}_{band}_EL.csv'
    return str(pattern_file(fname)), ''


def _apply_beam_tilt(src_path, study_folder, ebt_str):
    """Return path to elevation pattern with electrical beam tilt applied.

    When ebt_str represents zero, the original src_path is returned unchanged.
    Otherwise every angle in the first column is shifted by ebt_value and the
    result is saved to study_folder as EBT{ebt_str_safe}_{src_basename}.
    """
    try:
        ebt = float(ebt_str)
    except (ValueError, TypeError):
        return src_path

    if ebt == 0.0:
        return src_path

    safe = ebt_str.strip().replace('.', 'r')
    out_name = f'EBT{safe}_{Path(src_path).name}'
    out_path = Path(study_folder) / out_name

    rows = []
    with open(src_path, newline='', encoding='utf-8') as fh:
        for line in csv.reader(fh):
            if line:
                angle = float(line[0]) + ebt
                if angle <= 90:
                    rows.append([str(angle)] + line[1:])
            else:
                rows.append(line)

    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerows(rows)

    return str(out_path)


def derive_elevation_pattern(service_type, channel_str, ebt_str, study_folder):
    """Return path to the appropriate elevation pattern, creating it if needed.

    Applies beam tilt and saves the tilted pattern to study_folder when EBT
    is non-zero.  Returns None if the service type is unsupported (DTS).
    """
    path, warning = _default_elevation_pattern(service_type, channel_str)
    if warning:
        print(warning)
    if path is None:
        return None
    return _apply_beam_tilt(path, study_folder, ebt_str)


def apply_fcc_to_transmitter_conf(
    fcc, conf_path, dem_folder=None, azimuth_pattern=None,
    elevation_pattern=None,
):
    """Overwrite (or add) FCC-sourced keys in an existing transmitter.conf.

    Reads the file at conf_path, updates FCC-derived fields in the
    [transmitter] section, and writes the file back.  Keys are added when
    they do not already exist.

    When dem_folder is supplied, the antenna height is computed as
    fcc[13] (AMSL, metres) minus the DEM terrain elevation at the site.
    """
    cfg = configparser.ConfigParser()
    cfg.read(conf_path)
    if 'transmitter' not in cfg:
        cfg['transmitter'] = {}

    def _val(idx):
        return fcc[idx].strip() if len(fcc) > idx else ''

    # FCC lon is west longitude (positive = west); negate for WGS-84 east.
    lon_w_str = _val(12)
    lat = _val(11)
    erp = _val(15)
    tilt_down = _val(20)
    tilt_heading = _val(21)
    height_amsl_str = _val(13)
    channel_str = _val(2)

    lon_e_str = ''
    lon_e = None
    if lon_w_str:
        try:
            lon_e = -float(lon_w_str)
            lon_e_str = str(lon_e)
        except ValueError:
            pass

    if lon_e_str and lat:
        cfg['transmitter']['site_lon_lat'] = f'{lon_e_str},{lat}'
    if erp:
        cfg['transmitter']['erp_kw'] = erp
    if tilt_heading:
        cfg['transmitter']['antenna_tilt_heading_deg'] = tilt_heading
    if tilt_down:
        cfg['transmitter']['antenna_tilt_down_deg'] = tilt_down

    # Antenna height AGL = AMSL height – terrain elevation at site.
    if height_amsl_str and dem_folder and lon_e is not None and lat:
        try:
            height_amsl = float(height_amsl_str)
            lat_f = float(lat)
            terrain_m = _get_site_elevation_m(lon_e, lat_f, dem_folder)
            if terrain_m is None:
                # Tile missing — attempt a one-off download then retry.
                _tile_id = (
                    f'n{math.ceil(lat_f)}w{math.ceil(-lon_e):03d}'
                )
                try:
                    try:
                        from P1812CovCalc.usgs_dem_download import (
                            download_tiles,
                            is_valid_tile,
                        )
                    except ImportError:
                        from usgs_dem_download import (
                            download_tiles,
                            is_valid_tile,
                        )
                    if is_valid_tile(_tile_id):
                        print(
                            f'Downloading DEM tile {_tile_id}'
                            ' for site elevation…',
                            flush=True,
                        )
                        download_tiles(
                            [_tile_id], dem_folder,
                            lambda *_a: None,
                        )
                        terrain_m = _get_site_elevation_m(
                            lon_e, lat_f, dem_folder,
                        )
                except Exception:  # noqa: BLE001, S110
                    pass
            if terrain_m is not None:
                agl = round(height_amsl - terrain_m, 1)
                cfg['transmitter']['antenna_height_agl_m'] = str(agl)
        except ValueError:
            pass

    # Frequency from channel number: list is indexed from channel 2 onward.
    if channel_str:
        try:
            ch_num = int(channel_str)
            ch_idx = ch_num - 2
            if 0 <= ch_idx < len(_CHANNEL_FREQ_MHZ):
                freq_ghz = _CHANNEL_FREQ_MHZ[ch_idx] / 1000
                cfg['transmitter']['frequency_ghz'] = str(freq_ghz)
        except ValueError:
            pass

    cfg['transmitter']['azimuth_pattern'] = (
        azimuth_pattern if azimuth_pattern else DEFAULT_AZ_PATTERN
    )

    # Store FCC metadata so elevation pattern can be derived later if needed.
    service_str = _val(1)
    ebt_str = _val(19)
    if service_str:
        cfg['transmitter']['service_type'] = service_str
    if channel_str:
        cfg['transmitter']['channel'] = channel_str
    cfg['transmitter']['ebt_deg'] = ebt_str if ebt_str else '0'

    # Elevation pattern: use extracted CSV pattern if provided, else derive
    # the OET69 default and apply electrical beam tilt.
    if elevation_pattern:
        cfg['transmitter']['elevation_pattern'] = elevation_pattern
    else:
        el_pat, el_warn = _default_elevation_pattern(service_str, channel_str)
        if el_warn:
            print(el_warn)
        if el_pat:
            study_folder = Path(conf_path).parent
            el_pat = _apply_beam_tilt(el_pat, study_folder, ebt_str)
            cfg['transmitter']['elevation_pattern'] = el_pat

    with open(conf_path, 'w', encoding='utf-8') as fh:
        cfg.write(fh)


def study_folder_name(callsign, file_num):
    """Return a sanitised study folder name derived from callsign and file_num.

    Spaces in file_num are replaced with underscores.  When file_num does not
    already contain the callsign, the callsign is prepended with a hyphen.
    """
    name = file_num.replace(' ', '_')
    if callsign.upper() not in name.upper():
        name = f'{callsign}-{name}'
    return name
