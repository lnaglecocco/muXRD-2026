# muXRD-2026

Python code, [Topas](https://www.topas-academic.net/) input templates, and example raw diffraction data for fully-automated phase identification and Rietveld/Pawley refinement of spatially-resolved, micron-focused synchrotron X-ray diffraction (μXRD) data collected over the cross-section of a chemically inhomogeneous polycrystalline device.

## Overview

Micro-focused synchrotron diffraction lets a single cross-section scan collect a large number of diffraction patterns, one per pixel, across a device with spatially varying phase composition — anywhere from a few dozen to many tens of thousands of patterns, depending on the scan area and step size. Refining each pattern by hand is impractical, and simple linescans miss two-dimensional variation within layers. This repository provides a Python framework (`AnalysisEngine`, in `code/analysis_engine.py`) that drives Topas from the command line to:

- calibrate the instrument against a LaB6 standard,
- adaptively identify which candidate phases are present at each pixel of a 2D scan (without prior knowledge of the local device architecture), using a combination of peak-position checks, Rietveld goodness-of-fit comparisons, and Pawley/Rietveld scale-factor thresholds, and
- run automated Rietveld and Pawley refinements over the full grid, extracting lattice parameters, phase fractions, and fit-quality metrics as a function of position.

The method is demonstrated here as a case study on solid oxide electrolysis cells (SOECs). The overall workflow — adaptive phase identification followed by automated Topas refinement over a spatial grid — is intended to be reusable for other spatially heterogeneous electrochemical and energy-conversion devices, such as batteries, solid oxide fuel cells, and photovoltaic devices. However, applying it to a materially different system is not a drop-in change: the candidate phase list, the phase-specific checks used to decide when each phase is present, and the Topas input templates are all written around the specific chemistry and morphology of these SOECs, and would need to be substantially rewritten for a different class of device (see "Reuse and modification" below).

## Associated publication

This code accompanies:

> Nagle-Cocco, L. A. V., Crain, C. A., Dzara, M. J., Kiefer, M. A., Port, M. G., Ulucan, T. H., Van Winkle, M., Hathaway, O. & Strange, N. A. "Automating the analysis of micron-scale synchrotron diffraction data on inhomogeneous polycrystalline samples: a solid oxide electrolysis cell case study." *In preparation.*

**The full citation will be added here once the paper is published. If you use this code, please cite the paper above (full details to follow).**

## Repository structure

```
├── code/
│   ├── analysis_engine.py      # AnalysisEngine class: calibration, phase ID, refinement, plotting
│   ├── file_paths.py           # Local file path configuration (edit before running)
│   └── analyse_SOEC_data.py    # Example entry-point script running the full SOEC4/SOEC8 analysis
├── template_files/
│   ├── LaB6_calibration.INP    # Topas template for LaB6 instrument calibration
│   └── SOEC_analysis.INP       # Topas template for SOEC phase refinement
├── raw_data/
│   ├── Dec24_standard/         # LaB6 (NIST 660c) calibration standard diffraction data
│   ├── 2024-12_SOEC4/          # Spatially-resolved diffraction data, SOEC4 fragment
│   └── 2024-12_SOEC8/          # Spatially-resolved diffraction data, SOEC8 fragment
└── LICENSE
```

### Information on datasets

Data were collected at beamline 17-2 (Hong et al., 2025) at the Stanford Synchrotron Radiation Lightsource (SSRL), a high-brightness in-vacuum undulator beamline, using an anisotropic micro-focused x-ray beam (~2.0 × 1.5 μm for the fragments in `raw_data/`) rastered across the cross-section of each SOEC fragment. Two-dimensional diffraction images were collected with an Eiger 4M detector and integrated to 1D patterns. `raw_data/Dec24_standard/` contains the LaB6 (NIST 660c) calibration data used to fix the instrumental wavelength and peakshape parameters ahead of each sample analysis.

Two SOEC fragments, both cut from the same button cell into the "tombstone" morphology described in the paper, were measured in December 2024:

- **SOEC4** is the fragment presented in detail throughout the main text of the paper (Figures 1, 3–5), including the full spatial phase-identification case study and lattice-parameter/goodness-of-fit heatmaps, covering the air electrode, GDC barrier layer, YSZ electrolyte, and Ni/YSZ fuel electrode.
- **SOEC8** is a second fragment, referenced only briefly in the Supplementary Information (e.g. Figure S11b, as "another SOEC fragment measured in the same experiment"). Its analysis differs slightly from SOEC4: SOEC8 requires an additional candidate phase, tetragonal/3YSZ, which is not needed when analysing SOEC4 (see `allow_tetragonal_YSZ` in `code/analyse_SOEC_data.py`).

## Requirements

- Python 3, with `numpy`, `scipy`, and `matplotlib`.
- [**Topas**](https://www.topas-academic.net/) (Coelho, 2018), a licensed, commercial Rietveld refinement package. This code drives Topas via its command-line executable (`tc.exe`) and does not itself perform the crystallographic refinement — Topas must be installed and licensed separately. This code was developed and tested against **Topas 7**; it is not guaranteed to work unmodified with other Topas versions.
- Currently written and tested for Windows, with a hardcoded default Topas executable path (`c:\topas7\tc.exe`) and Windows-style file paths.

## Setup

1. Clone this repository.
2. Install Topas and locate its `tc.exe` executable.
3. Edit `code/file_paths.py` to point `repository_path` at your local clone of this repository. This sets the calibrant, raw data, working (output), and template directories used by the rest of the code.
4. Make sure the `topas_exe` path used by `AnalysisEngine` actually matches where `tc.exe` is installed on your machine: the default is `c:\topas7\tc.exe`, so either install Topas at that exact location, or explicitly pass your own path as `topas_exe=<path to tc.exe>` when constructing `AnalysisEngine` (as in `code/analyse_SOEC_data.py`). A mismatch here will cause `AnalysisEngine` to raise an error on construction, since it checks that `topas_exe` exists.

## Usage

The example entry-point script is `code/analyse_SOEC_data.py`:

```python
from analysis_engine import *

# initialise engine (runs LaB6 calibration on construction)
engine_Dec24 = AnalysisEngine(
    energy=11,
    calibrant_path=global_calibrant_path,
    working_directory=global_working_directory,
    pixel_width=2.0,   # microns per pixel, x-direction
    pixel_height=1.5,  # microns per pixel, y-direction
    calibrant_cap_diameter=0.61,
    xye_datafile_skiprows=40,
)

# run the automated phase-identification and refinement protocol over a full 2D scan
engine_Dec24.run_SOEC_analysis(
    SOEC_data_folder="2024-12_SOEC4",
    current_collector_phase="Ag_phase",
    starting_zero_error=0.01,
    refine_zero_error=False,
    allow_tetragonal_YSZ=False,  # not present in SOEC4, but present in SOEC8
)
```

Running `run_SOEC_analysis` for a given data folder will, for every pixel in the scan: identify which candidate phases are present, refine them with Topas (Rietveld and/or Pawley as appropriate), and write out per-pixel lattice parameters, phase scale factors/intensities, goodness-of-fit metrics, and diagnostic heatmaps/plots to the configured working directory.

Zero error is fixed (rather than freely refined) by default, since free refinement was found to correlate spuriously with lattice parameters (see Figure S5 of the Supplementary Information).

## Reuse and modification

The candidate phase list, phase-assignment thresholds, and peakshape model are specific to the chemistry and morphology of the SOECs studied here. Applying this code to a different device or dataset (as discussed in the paper's Conclusion) will require changes at two levels: the Topas input template, and the Python phase-identification logic that drives it.

**Rewriting the Topas template (`template_files/SOEC_analysis.INP`):** each candidate phase in the template is wrapped in a Topas preprocessor block of the form:

```
'#define my_new_phase
...
#ifdef my_new_phase
    str( ... )                 ' space group, scale factor, etc.
        Cubic(abc_my_new_phase 5.0 min 4.9 max 5.1)
    ...
#endif
```

At the top of the file, every phase's `#define` line is commented out (with a leading `'`) by default. At run time, `AnalysisEngine` rewrites the template for each pixel, uncommenting the `#define` line for exactly those phases in `phases_to_include` for that pixel (see `__SOEC_line_editing_method`), which activates the corresponding `#ifdef ... #endif` block and includes that phase's structural model in the refinement; every other phase's block stays inactive. To add support for a new phase, you would:

1. Add a new `'#define my_new_phase` line near the top of the `.INP` template alongside the existing ones.
2. Add a new `#ifdef my_new_phase ... #endif` block containing the Topas structural model for that phase (space group/`str` definition, starting lattice parameters and bounds, scale factor, and any phase-specific peak-shape or size/strain parameters).
3. Make sure the phase name used in the `#define`/`#ifdef` lines exactly matches the string you will pass around in Python (e.g. in `phases_to_include`).

**Updating the phase-identification logic (`analysis_engine.py`):** for each phase, there is a corresponding `__check_for_<phase>` style method (or equivalent logic in `automate_SOEC_analysis`) that decides, per pixel, whether that phase should be tested for at all, based on characteristic peak positions, and then whether it is accepted based on Rietveld goodness-of-fit improvement, refined scale factor, or Pawley peak intensity thresholds (see Figure 2 of the paper for the general algorithm). Supporting a genuinely different chemistry (e.g. a battery electrode rather than an SOEC) means writing new phase-check methods for the relevant phases, working out sensible characteristic peaks and thresholds for that system, and likely removing SOEC-specific logic (such as the spinel-counting and electrode-position heuristics) that doesn't apply. This is a substantial rewrite rather than a parameter change, and should be scoped accordingly.

## License

Released under the MIT License — see [`LICENSE`](LICENSE). Reuse of the code, with or without modification, is welcomed, with credit given by citing the paper above.
