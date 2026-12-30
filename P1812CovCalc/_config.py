"""Shared configuration helpers for P1812CovCalc modules."""

import configparser
import os
from pathlib import Path

_PKG_PATTERNS = Path(__file__).parent / 'Antenna_Patterns'
_PKG_DATA = Path(__file__).parent / 'data'


def find_config_path():
    """Return path to file_paths.conf.

    Resolution order:
      1. P1812COVCONFIG environment variable
      2. platformdirs user data directory
      3. Dev fallback: file_paths.conf next to the project root
    """
    env = os.environ.get('P1812COVCONFIG')
    if env:
        return Path(env)
    try:
        from platformdirs import user_data_dir
        p = Path(user_data_dir('P1812CovCalc')) / 'file_paths.conf'
        if p.exists():
            return p
    except ImportError:
        pass
    return Path(__file__).parent.parent / 'file_paths.conf'


def strip_quotes(value):
    """Remove one pair of quotes surrounding a path, if present.

    Windows' "Copy as path" adds them, and they are not part of the path.
    """
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        return value[1:-1].strip()
    return value


def read_file_paths_conf():
    """Return a ConfigParser loaded from file_paths.conf (or empty)."""
    cfg = configparser.ConfigParser()
    cfg.read(find_config_path())
    if 'paths' in cfg:
        for key, value in cfg.items('paths', raw=True):
            stripped = strip_quotes(value)
            if stripped != value:
                cfg['paths'][key] = stripped
    return cfg


def pattern_file(name):
    """Return the path of a bundled antenna pattern file.

    The copy in Antenna_Patterns beside file_paths.conf is preferred, so
    that user edits apply.  The packaged file is the fallback.
    """
    user_file = find_config_path().parent / 'Antenna_Patterns' / name
    if user_file.is_file():
        return user_file
    return _PKG_PATTERNS / name


def nlcd_table_file(name):
    """Return the path of a bundled NLCD clutter table.

    The copy in NLCD_Tables beside file_paths.conf is preferred, so that
    user edits apply.  The packaged file is the fallback.
    """
    user_file = find_config_path().parent / 'NLCD_Tables' / name
    if user_file.is_file():
        return user_file
    return _PKG_DATA / name


def resolve_pattern_path(file_path):
    """Redirect a packaged pattern path to the user's copy.

    Older transmitter.conf files name the packaged patterns directly.
    Any other path is returned unchanged.
    """
    path = Path(file_path)
    if path.parent == _PKG_PATTERNS:
        return str(pattern_file(path.name))
    return file_path
