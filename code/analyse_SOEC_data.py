"""
Example entry-point script (referenced in the repository README) for running the
full automated phase-identification and refinement protocol on the two SOEC
fragments provided in raw_data: SOEC4 and SOEC8 (discussed in the README). 
This script is intended to be run from the command line (e.g. in Anaconda Prompt) 
after editing the file_paths.py file to set the correct repository path for your 
local clone of this repository.
"""

from analysis_engine import *

#initialise engine
engine_Dec24 = AnalysisEngine(
    energy=11,
    calibrant_path = global_calibrant_path,
    working_directory = global_working_directory,
    pixel_width = 2.0,   # Microns per pixel in the x-direction
    pixel_height = 1.5,  # Microns per pixel in the y-direction
    calibrant_cap_diameter = 0.61,
    xye_datafile_skiprows=40,
)

#run analysis
engine_Dec24.run_SOEC_analysis(
    SOEC_data_folder = "2024-12_SOEC4",
    rerun_refinements = False,
    current_collector_phase = "Ag_phase",
    remake_plots=False,
    starting_zero_error=0.01,
    refine_zero_error=False,
    allow_tetragonal_YSZ = False, # not present in SOEC4 
)