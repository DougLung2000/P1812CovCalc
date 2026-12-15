"""Utilities for importing FCC facility data into P1812CovCalc studies."""

import csv
from pathlib import Path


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


def study_folder_name(callsign, file_num):
    """Return a sanitised study folder name derived from callsign and file_num.

    Spaces in file_num are replaced with underscores.  When file_num does not
    already contain the callsign, the callsign is prepended with a hyphen.
    """
    name = file_num.replace(' ', '_')
    if callsign.upper() not in name.upper():
        name = f'{callsign}-{name}'
    return name
