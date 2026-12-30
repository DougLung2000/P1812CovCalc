# P1812CovCalc
P1812CovCalc is a Wrapper for py1812 from https://github.com/eeveetza/Py1812 to create point-to-point and point-to-multipoint coverages studies. Coverage is calculated coverage using azimuth and elevation antenna patterns. Spherical geometry is used to add mechanical tilt.
## Features
- Transmit locations and antenna patterns can be defined in the _transmitter.conf_ file or created from a facility in an FCC TVStudy facility exported csv file.
- Receive locations are defined in a csv file with longitude, latitude, and receive antenna height for each location to be studied. A receive site name is optional and extra info, such as measured field strength or power, can be added. 
- A receive locations csv file covering the area around a transmitter can be generated in the program after specifying area radius, point-spacing, and receive antenna height.
- Calculations are performed using the P1812 module from Py1812. Study settings are defined in the transmitter.conf file.
- Clutter height may be added to the path analysis. It is calculated using an included look up table based on ITU-R P.1812 values using USGS NLCD land cover codes. To speed calculation, the program extracts and caches a bounding box from the full continental U.S. geotiff file before path processing.
- Clutter loss may be added to the calculated field strength at the receive location, based on an included csv table which calculates clutter loss based on land cover at the receive location, the frequency, and the height of the receive antenna. 
- Different clutter height and clutter loss calculation tables using the same format as the included files can be specified in the file_paths.conf file.
- Output includes a text file listing settings and antenna pattern files used, a csv file based on the receive locations file including site name and extra info with added columns for field strength before and after pattern loss, the pattern elevation and azimuth to the receive location or first obstruction, if present, at the transmit antenna, and the receive site elevation. This data is also available in a geopackage file that can be dragged and dropped into QGIS or other GIS program for mapping. 
- Calculating paths to a large number of receive locations can take a long time, depending on CPU performance and number of  threads. After the initial set of path calculations is completed an estimate of the calculation time and percent remaining is displayed. 
- Path calculations stored in the output csv file may be reloaded into the study for calculating coverage with different transmitter antenna patterns. If no other parameters are changed, this allows quickly analyzing coverage with different antenna patterns and orientation without the need to recalculate the paths. 
## Installation
- This program has been successfully installed on Linux (Fedora 45) and Windows 11. Verify Python and git are iinstalled and available from the command line. If not, install them before attempting to install P1812CovCalc. 
- Download the NLCD land-use data for the continental U.S. or other available area from [https://www.mrlc.gov/data](https://www.mrlc.gov/data?f%5B0%5D=project_tax_term_term_parents_tax_term_name%3AAnnual%20NLCD)
- Clone this repository or download and decompress the zip file.
- In the **P1812CovCalc-main** directory, run the _install.py_ program

        `python install.py`
- The installer will create a **P1812CovCalc-venv** directory. The default location is the home folder. It will create a virtual environment and install Python 3.14 and required dependencies, including _Py1812_ from the [https://github.com/eeveetza/Py1812](https://github.com/eeveetza/Py1812) repository, in the environment.
- The installer will also create a **resources** directory. The default location is inside the virtual environment directory (**P1812CovCalc-venv/resources**). This contains the editable default parameters used by the program, including FCC OET-69 elevation pattern files (in **Antenna_Patterns**) and land cover to clutter height and loss tables (in **NLCD_Tables**). It also contains a **Population** directory; the installer downloads _us_hybrid_pop_hh.csv_ (about 220 MB) there from the V26.2 release, or copies a local file you specify. 
- The program will download USGS DEM files as needed, but the installer will prompt for the location to save these files. If the files are already available on the computer, enter the path to the existing USGS DEM 1-second geotiff files. 
- For clutter calculations the USGS NLCD geotiff is required. Enter the path to the _Annual_NLCD_LndCov_2025_CU_C1V2.tif_ file or similar file previously downloaded. 
- The installer will prompt for a location for the study folder.  Accept the default location or enter a different one. This folder contains the settings specific to a study, including locations and input and output data. 
- The _P1812_ module from _Py1812_ requires the _P1812.npz_ file which is not included. See [https://github.com/eeveetza/Py1812#integrating-itu-digital-products](https://github.com/eeveetza/Py1812#integrating-itu-digital-products) for information on how to create and use this file. This file MUST be created before the program is run. If a copy has been created before running the installer, the installer will prompt for the file location and copy it into the correct location in the virtual environment. 
- Change to the **P1812CovCalc-venv** directory BEFORE attempting to run the program. 

## Operation
1. From the **P1812CovCalc-venv** folder, start the program with:
`./p1812covmap`
2. A window will open with multiple options. 
3. To create a new study with new transmitter site data, select "New Folder". This will create a new study folder using the name entered in the text box and input and output folders in that folder. It will create a default transmitter.conf file which will have to be edited using any available plain text editor. If a transmitter.conf file from another study is available it can be copied over the sample one.
4. Alternatively, if a csv file generated using the "export" command on a facility shown in TVStudy is available, load it into the program using the "Create a study" button at the upper left of the window. It will create the required folders and transmitter.conf file using data from the TVStudy csv file. The create study button will eventually include options for loading an existing transmitter.conf file from another folder or creating or editing a transmitter.conf file without using a separate text editor. 
5. Once the study folder has been created and transmitter.conf edited, if needed, select "Open Folder" to load the newly created folder. This option may also be used to load existing study folders. 
6. Verify the desired study folder name appears in the list window under P1812CovCalc.
7. Load or create a receive_location file using the "Change Locations"button. 
8. "Load receive locations" allows selecting an existing file with receive locations
9. "Generate new" opens a window allowing creation of a new receive locations csv file. The file name can be edited (default is _receive_locations.csv_), the study radius entered (default is 85 km), the point spacing (default is 500 meters), and the receive antenna height (default is 3.1 meters).
10. "Census Blocks" creates a locations csv file (default name _pop_locations.csv_) from the census blocks within the radius entered, using the receive antenna height entered. Population and households are written to _population_ and _households_ columns after the standard receive location columns, and are carried through to the output csv and geopackage files.
11. "Load output study" allows loading a P1812CovCalc output csv file with calculated field strength before pattern loss is added to allow running a new study with different antenna pattern(s) without re-calculating path loss. 
12. "Settings", available in the main menu and in "Study Locations", allows selecting use of clutter height and/or clutter loss and whether a geopackage is to be created in the output folder. It also allows entering the path profile sampling interval. Default is 100 meters.
13. Once settings and parameters are complete and the information is correct in main window list below P1812CovCalc, select "Calculate Coverage" to start the study. A new window will open showing the study progress. Once the study is complete, close the window or start a new study. 
14. Results are in the study folder's "output" folder. 
