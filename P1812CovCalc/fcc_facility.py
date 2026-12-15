"""Utilities for importing FCC facility data into P1812CovCalc studies."""

import csv
from pathlib import Path


def check_fcc_facility_csv(path):
    """Check whether path looks like an FCC facility CSV export.

    The file is considered valid when the first value in the first row
    is either the literal string '$pattern' or begins with one of the
    FCC call-sign prefixes K, N, or W (case-insensitive).

    Returns (ok: bool, message: str).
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
    except OSError as exc:
        return False, f'Could not open file: {exc}'

    if ok:
        return True, 'File loaded.'
    return False, f'Unable to use data from {path.name}'
