"""Shared configuration helpers for P1812CovCalc modules."""

import configparser
import os
from pathlib import Path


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


def read_file_paths_conf():
    """Return a ConfigParser loaded from file_paths.conf (or empty)."""
    cfg = configparser.ConfigParser()
    cfg.read(find_config_path())
    return cfg
