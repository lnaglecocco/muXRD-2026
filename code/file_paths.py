"""
Local file path configuration for this repository, imported (via `from file_paths
import *`) by analysis_engine.py and analyse_SOEC_data.py. Edit `repository_path`
below to match where you have cloned this repository before running any analysis;
everything else here is derived from it and shouldn't normally need to change.
"""

# set filepaths
repository_path = r"C:\Users\lnc\Documents\GitHub\muXRD-2026"

global_calibrant_path = rf"{repository_path}\raw_data\Dec24_standard\LaB6_NIST660c_JZL_C.xye"
global_data_path = rf"{repository_path}\raw_data"
global_working_directory = rf"{repository_path}\output_data"
global_template_directory = rf"{repository_path}\template_files"