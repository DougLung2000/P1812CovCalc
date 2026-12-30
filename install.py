"""P1812CovCalc installer / setup wizard.

Run with any Python 3.9+ interpreter:
    python install.py

The wizard will:
  1. Locate or verify a Python 3.14 interpreter.
  2. Create a virtual environment at a directory you choose.
  3. Install P1812CovCalc and all dependencies into it.
  4. Ask where you want data files, studies, DEM tiles, and NLCD raster.
  5. Write file_paths.conf to your data directory.
  6. Copy bundled data files (antenna patterns, clutter tables) to your
     data directory.
  7. Create a launcher script so you can run the app without activating
     the venv manually.
  8. Print next-step instructions for the ITU data files and NLCD raster.

Re-running this script on an existing install upgrades the venv in place
and skips the directory questions if file_paths.conf already exists.
"""

import configparser
import platform
import shutil
import subprocess
import sys
import textwrap
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
CONF_TEMPLATE = HERE / 'file_paths.conf.template'
POPULATION_FILE = 'us_hybrid_pop_hh.csv'
POPULATION_URL = (
    'https://github.com/DougLung2000/P1812CovCalc/releases/download/'
    f'V26.2/{POPULATION_FILE}'
)


def _strip_quotes(value):
    """Remove one pair of quotes surrounding a path, if present."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        return value[1:-1].strip()
    return value


def _ask(prompt, default):
    """Prompt the user, returning default if they press Enter."""
    display = f'{prompt} [{default}]: '
    try:
        answer = _strip_quotes(input(display))
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)
    return answer if answer else str(default)


def _yn(prompt, default=True):
    """Ask a yes/no question."""
    suffix = ' [Y/n]: ' if default else ' [y/N]: '
    try:
        answer = input(prompt + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)
    if not answer:
        return default
    return answer.startswith('y')


def _header(text):
    print()
    print('=' * 60)
    print(f'  {text}')
    print('=' * 60)


def _run(cmd, **kwargs):
    """Run a command, raise on failure."""
    result = subprocess.run(cmd, check=False, **kwargs)
    if result.returncode != 0:
        print(f'\nError running: {" ".join(str(c) for c in cmd)}')
        sys.exit(result.returncode)
    return result


# ---------------------------------------------------------------------------
# Step 1 — Find Python 3.14
# ---------------------------------------------------------------------------

def find_python314():
    """Return path to a Python 3.14 interpreter."""
    candidates = ['python3.14', 'python3', 'python']
    for name in candidates:
        path = shutil.which(name)
        if not path:
            continue
        try:
            out = subprocess.check_output(
                [path, '-c', 'import sys; print(sys.version_info[:2])'],
                text=True,
            ).strip()
            if out == '(3, 14)':
                return path
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
    return None


# ---------------------------------------------------------------------------
# Step 2 — Create / update venv
# ---------------------------------------------------------------------------

def setup_venv(venv_dir, python_exe):
    """Create or update the virtual environment."""
    venv_dir = Path(venv_dir)
    python_in_venv = (
        venv_dir / 'bin' / 'python'
        if platform.system() != 'Windows'
        else venv_dir / 'Scripts' / 'python.exe'
    )
    if python_in_venv.exists():
        print(f'  Existing venv found at {venv_dir} — upgrading.')
    else:
        print(f'  Creating venv at {venv_dir} …')
        _run([python_exe, '-m', 'venv', str(venv_dir)])

    pip = (
        venv_dir / 'bin' / 'pip'
        if platform.system() != 'Windows'
        else venv_dir / 'Scripts' / 'pip.exe'
    )
    print('  Upgrading pip …')
    _run([str(pip), 'install', '--quiet', '--upgrade', 'pip', 'setuptools'])

    # Py1812 is not on PyPI; install from GitHub unless already present.
    _py1812_ok = subprocess.run(
        [str(python_in_venv), '-c', 'import Py1812'],
        check=False, capture_output=True,
    ).returncode == 0
    if _py1812_ok:
        print('  Py1812 already installed — skipping.')
    else:
        print('  Installing Py1812 from GitHub …')
        _run([str(pip), 'install', '--quiet',
              'git+https://github.com/eeveetza/Py1812.git'])

    print('  Installing P1812CovCalc and dependencies …')
    _run([str(pip), 'install', '--quiet', str(HERE)])
    print('  Done.')
    return str(python_in_venv)


def install_p1812_npz(python_in_venv):
    """Copy an existing P1812.npz into the venv's Py1812 package directory.

    Returns True if the file was copied, False if the user skipped.
    """
    # Check whether P1812.npz is already present in the installed package.
    _check_script = (
        'from importlib.resources import files; '
        'p = files("Py1812").joinpath("P1812.npz"); '
        'print("exists" if p.is_file() else "missing")'
    )
    result = subprocess.run(
        [python_in_venv, '-c', _check_script],
        check=False, capture_output=True, text=True,
    )
    already_there = result.returncode == 0 and result.stdout.strip() == 'exists'
    if already_there:
        print('  P1812.npz already present in Py1812 package — skipping.')
        return True

    print()
    print('  P1812.npz is NOT present in the Py1812 package.')
    print('  If you already have a copy of P1812.npz you can supply its path')
    print('  now to skip the ITU data-file download steps.')
    src_str = _ask('  Path to existing P1812.npz (leave blank to skip)', '')
    if not src_str:
        return False

    src = Path(src_str).expanduser().resolve()
    if not src.is_file():
        print(f'  File not found: {src}  — skipping.')
        return False

    # Locate the installed Py1812 package directory.
    _loc_script = (
        'import Py1812, os; '
        'print(os.path.dirname(Py1812.__file__))'
    )
    result2 = subprocess.run(
        [python_in_venv, '-c', _loc_script],
        check=False, capture_output=True, text=True,
    )
    if result2.returncode != 0 or not result2.stdout.strip():
        print('  Could not locate Py1812 package directory — skipping.')
        return False

    dst = Path(result2.stdout.strip()) / 'P1812.npz'
    shutil.copy2(src, dst)
    print(f'  P1812.npz → {dst}')
    return True


# ---------------------------------------------------------------------------
# Step 3 — Gather directory paths from user
# ---------------------------------------------------------------------------

def find_existing_conf(venv_dir):
    """Return the file_paths.conf of an earlier install, or None.

    Looks in the venv's resources directory first, then at the path set
    in the launcher script, which covers a custom data directory.
    """
    conf = venv_dir / 'resources' / 'file_paths.conf'
    if conf.is_file():
        return conf
    for name in ('p1812covmap', 'p1812covmap.bat'):
        launcher = venv_dir / name
        if not launcher.is_file():
            continue
        for line in launcher.read_text().splitlines():
            _, found, value = line.partition('P1812COVCONFIG=')
            if found:
                conf = Path(value.strip().strip('"'))
                if conf.is_file():
                    return conf
    return None


def gather_paths(existing_conf, venv_dir):
    """Return a dict of path strings from user input."""
    if existing_conf and _yn(
        f'\n  file_paths.conf found at {existing_conf}.\n'
        '  Keep existing directory settings?',
    ):
        cfg = configparser.ConfigParser()
        cfg.read(existing_conf)
        p = cfg['paths']
        return {
            'keep':         True,
            'data_dir':     str(existing_conf.parent),
            'study_folder': _strip_quotes(p.get('study_folder', '')),
            'tif_dir':      _strip_quotes(p.get('tif_dir', '')),
            'lu_file':      _strip_quotes(p.get('lu_file', '')),
        }

    home = Path.home()
    resources_dir = venv_dir / 'resources'
    _header('Directory setup')
    print(textwrap.dedent("""\
        Please enter the directories for each path.
        Press Enter to accept the default shown in [brackets].
    """))

    data_dir = Path(_ask(
        '  Data directory (file_paths.conf, antenna patterns, clutter tables)',
        resources_dir,
    ))
    study_dir = Path(_ask(
        '  Studies directory (study folders are created here)',
        home / 'P1812CovCalc-studies',
    ))
    dem_dir = Path(_ask(
        '  USGS DEM directory (1-arc-second GeoTIFF tiles)',
        data_dir / 'USGS_DEM',
    ))
    lu_file = _ask(
        '  NLCD land-cover raster (.tif) — full path\n'
        '  (leave blank to set later in file_paths.conf)',
        '',
    )
    return {
        'data_dir':     str(data_dir),
        'study_folder': str(study_dir),
        'tif_dir':      str(dem_dir),
        'lu_file':      lu_file,
    }


# ---------------------------------------------------------------------------
# Step 4 — Write file_paths.conf and copy data files
# ---------------------------------------------------------------------------

def _copy_if_missing(src, dst):
    """Copy src to dst unless dst already exists."""
    if dst.exists():
        print(f'  Keeping {dst}')
        return
    shutil.copy2(src, dst)
    print(f'  {src.name} → {dst}')


def _move_old_table(old, new, conf_path):
    """Move a table from its earlier location unless the config names it."""
    if new.exists() or not old.is_file():
        return
    if conf_path.is_file() and str(old) in conf_path.read_text():
        return
    shutil.move(old, new)
    print(f'  Moved {old.name} → {new}')


def _download(url, dst):
    """Download url to dst, leaving no partial file behind.

    Returns True on success.
    """
    part = dst.with_name(dst.name + '.part')
    try:
        urllib.request.urlretrieve(url, part)
        part.replace(dst)
    except OSError as err:
        print(f'  Download failed: {err}')
        return False
    finally:
        part.unlink(missing_ok=True)
    return True


def install_population_file(data_dir):
    """Create the Population directory and add the population CSV to it.

    The file is downloaded from the GitHub release unless the user
    supplies a local copy.  An existing copy is never overwritten.
    """
    pop_dir = data_dir / 'Population'
    pop_dir.mkdir(parents=True, exist_ok=True)
    dst = pop_dir / POPULATION_FILE
    if dst.exists():
        print(f'  Keeping {dst}')
        return

    local = HERE / POPULATION_FILE
    src_str = _ask(
        f'  Path to {POPULATION_FILE} (leave blank to download, about 220 MB)',
        local if local.is_file() else '',
    )
    if src_str:
        src = Path(src_str).expanduser()
        if src.is_file():
            shutil.copy2(src, dst)
            print(f'  {POPULATION_FILE} → {dst}')
            return
        print(f'  File not found: {src}  — downloading instead.')

    print(f'  Downloading {POPULATION_FILE} …')
    if _download(POPULATION_URL, dst):
        print(f'  {POPULATION_FILE} → {dst}')
    else:
        print(f'  Add it later to {pop_dir} from:\n    {POPULATION_URL}')


def write_config(paths, venv_python):
    """Write file_paths.conf and copy bundled data files to data_dir.

    Data files already in data_dir are never overwritten.  When the
    existing settings are kept, file_paths.conf is left untouched.
    """
    data_dir = Path(paths['data_dir'])
    data_dir.mkdir(parents=True, exist_ok=True)

    # Locate bundled package data files via installed package location.
    try:
        result = subprocess.check_output(
            [venv_python, '-c',
             ('import P1812CovCalc; '
              'from pathlib import Path; '
              'print(Path(P1812CovCalc.__file__).parent)')],
            text=True,
        ).strip()
        pkg_dir = Path(result)
    except subprocess.CalledProcessError:
        pkg_dir = HERE / 'P1812CovCalc'

    # Copy antenna patterns and clutter data files.
    dst_patterns = data_dir / 'Antenna_Patterns'
    dst_patterns.mkdir(exist_ok=True)
    src_patterns = pkg_dir / 'Antenna_Patterns'
    for src in sorted(src_patterns.glob('*.csv')):
        _copy_if_missing(src, dst_patterns / src.name)

    tables_dir = data_dir / 'NLCD_Tables'
    tables_dir.mkdir(exist_ok=True)
    heights = tables_dir / 'NLCD_Clutter_Heights_P1812.txt'
    losses = tables_dir / 'NLCD_Clutter_Loss.csv'
    for dst in (heights, losses):
        _move_old_table(
            data_dir / dst.name, dst, data_dir / 'file_paths.conf',
        )
        src = pkg_dir / 'data' / dst.name
        if src.exists():
            _copy_if_missing(src, dst)

    # Create DEM directory.
    dem_dir = Path(paths['tif_dir'])
    if paths['tif_dir']:
        dem_dir.mkdir(parents=True, exist_ok=True)
        print(f'  USGS DEM directory: {dem_dir}')

    # Write file_paths.conf.
    conf_path = data_dir / 'file_paths.conf'
    if paths.get('keep'):
        print(f'  Keeping {conf_path}')
        return conf_path
    az_pattern = str(dst_patterns / 'Non_Directional_AZ.csv')
    conf_lines = [
        '# P1812CovCalc file path configuration\n',
        '# Edit paths below to match your local file system.\n',
        '# See file_paths.conf.template for full documentation.\n',
        '\n',
        '[paths]\n',
        '\n',
        '# Directory containing USGS 1-arc-second DEM GeoTIFF tiles\n',
        f'tif_dir = {paths["tif_dir"]}\n',
        '\n',
        '# Full NLCD land-cover raster (.tif)\n',
        '# Update this path whenever you switch to a newer NLCD release.\n',
        f'lu_file = {paths["lu_file"]}\n',
        '\n',
        '# Clutter height lookup (blank = use bundled default)\n',
        f'clutter_height_lookup = {heights}\n',
        '\n',
        '# Clutter loss lookup CSV (blank = use bundled default)\n',
        f'clutter_loss_lookup = {losses}\n',
        '\n',
        '# Directory where study folders are created\n',
        f'study_folder = {paths["study_folder"]}\n',
        '\n',
        '# Default azimuth antenna pattern\n',
        f'azimuth_pattern = {az_pattern}\n',
    ]
    conf_path.write_text(''.join(conf_lines))
    print(f'  file_paths.conf → {conf_path}')
    return conf_path


# ---------------------------------------------------------------------------
# Step 5 — Create launcher script
# ---------------------------------------------------------------------------

def write_launcher(venv_dir, conf_path):
    """Write a launcher script that sets P1812COVCONFIG and runs the app."""
    venv_dir = Path(venv_dir)
    if platform.system() == 'Windows':
        launcher = venv_dir / 'p1812covmap.bat'
        launcher.write_text(
            f'@echo off\n'
            f'set P1812COVCONFIG={conf_path}\n'
            f'"{venv_dir / "Scripts" / "python.exe"}"'
            f' -m P1812CovCalc %*\n',
        )
    else:
        launcher = venv_dir / 'p1812covmap'
        launcher.write_text(
            '#!/bin/sh\n'
            f'export P1812COVCONFIG="{conf_path}"\n'
            f'exec "{venv_dir / "bin" / "python"}" -m P1812CovCalc "$@"\n',
        )
        launcher.chmod(0o755)
    print(f'  Launcher → {launcher}')
    return launcher


# ---------------------------------------------------------------------------
# Step 6 — Print next steps
# ---------------------------------------------------------------------------

def print_next_steps(launcher, conf_path, paths, npz_installed=False):
    """Print post-installation instructions."""
    _header('Installation complete')
    print(f'\n  Launcher:        {launcher}')
    print(f'  Configuration:   {conf_path}')
    print(f'  Studies folder:  {paths["study_folder"]}')
    print(f'  USGS DEM folder: {paths["tif_dir"]}')
    print()

    if npz_installed:
        p1812_step = (
            '1.  Py1812 ITU data files  ✓  (P1812.npz already installed)\n'
        )
    else:
        p1812_step = textwrap.dedent("""\
            1.  Py1812 ITU data files  ** ACTION REQUIRED **
                P1812.npz was not supplied.  Download the required ITU data
                files and create P1812.npz by following the setup instructions
                at:
                  https://github.com/eeveetza/Py1812
        """)

    print(textwrap.dedent(f"""\
        NEXT STEPS
        ----------
        {p1812_step}
        2.  NLCD land-cover raster
            Download the latest annual bundle for the continental US:
              https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2025_CU_C1V2.zip
            Extract the .tif file and set lu_file in:
              {conf_path}
            Update that path whenever you switch to a newer NLCD release.

            Other / non-CONUS files are available at:
              https://www.mrlc.gov/data
            Use the "Land Cover" filter under "Products" on the left panel.

        3.  USGS DEM tiles
            Tiles are auto-downloaded by the program when needed, or you
            can pre-populate the DEM folder:
              {paths["tif_dir"]}

        4.  Run the application
            Change to the venv directory and launch:
              cd {launcher.parent}
              ./{launcher.name}
    """))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    _header('P1812CovCalc Setup Wizard')

    # --- Find Python 3.14 ---
    py = find_python314()
    if py is None:
        print('\nPython 3.14 is required but was not found on your PATH.')
        print('Install it (e.g. sudo dnf install python3.14) and re-run.')
        sys.exit(1)
    print(f'\n  Using Python 3.14 interpreter: {py}')

    # --- Choose venv location ---
    _header('Virtual environment')
    default_venv = Path.home() / 'P1812CovCalc-venv'
    venv_dir = Path(_ask(
        '  Virtual environment directory',
        default_venv,
    )).expanduser().resolve()

    venv_python = setup_venv(venv_dir, py)

    # --- Offer to copy an existing P1812.npz ---
    _header('Py1812 data file (P1812.npz)')
    _npz_installed = install_p1812_npz(venv_python)

    # --- Gather paths ---
    existing_conf = find_existing_conf(venv_dir)
    paths = gather_paths(existing_conf, venv_dir)

    # --- Write config & copy data ---
    _header('Writing configuration and data files')
    conf_path = write_config(paths, venv_python)

    install_population_file(Path(paths['data_dir']))

    # Optionally create studies directory.
    study_dir = Path(paths['study_folder'])
    study_dir.mkdir(parents=True, exist_ok=True)

    # --- Launcher ---
    _header('Creating launcher')
    launcher = write_launcher(venv_dir, conf_path)

    # --- Done ---
    print_next_steps(launcher, conf_path, paths, _npz_installed)


if __name__ == '__main__':
    main()
