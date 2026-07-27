"""
Automated phase identification and Rietveld/Pawley refinement of spatially-resolved,
micron-focused synchrotron diffraction (muXRD) data, driving Topas from the command
line. Built around the SOEC (solid oxide electrolysis cell) case study described in
Nagle-Cocco et al. (in preparation) - see the repository README for the scientific
background and for notes on adapting the candidate phase list to other systems.
"""

# imports
import os 
import re
import subprocess
import datetime
import warnings
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.signal import find_peaks

# set filepaths
from file_paths import *

# define object
class AnalysisEngine:
    """
    Drives Topas (developed and tested against Topas 7) from Python to calibrate
    against a LaB6 standard and then run automated Rietveld/Pawley refinement over
    one or more diffraction patterns. An instance holds the calibration, wavelength
    and working directory for a single measurement session. `run_SOEC_analysis` is
    the main entry point for processing a full 2D scan of an SOEC fragment;
    `automate_SOEC_analysis` and `run_SOEC_refinement` do the work for a single
    diffraction pattern.
    """
    def __init__(
            self, 
            calibrant_path=global_calibrant_path,
            calibrant_type="LaB6",
            calibrant_cap_diameter = 0.5, #mm
            energy=11,
            topas_exe = r'c:\topas7\tc.exe',
            make_plot_calibration=True,
            working_directory=global_working_directory,
            calibration_working_directory=None,
            x_axis_plotting="Q",
            x_range_plotting=None,
            pixel_width = 2.0,   # Microns per pixel in the x-direction
            pixel_height = 1.5,  # Microns per pixel in the y-direction
            xye_datafile_skiprows = 40, # how many lines of metadata in xye file
        ):
        """
        Construct an AnalysisEngine for one measurement session: validate the supplied
        paths and options, create the working/calibration directories if they don't
        exist, and immediately run the LaB6 calibration (run_calibration) to fix the
        wavelength and instrumental peakshape parameters used by every later refinement.

        Args:
            calibrant_path: path to the LaB6 calibration standard .xye file.
            calibrant_type: calibrant identifier; only "LaB6" is currently supported.
            calibrant_cap_diameter: capillary diameter of the calibrant, in mm (or
                                    None).
            energy: X-ray energy in keV (1-100), used to compute the wavelength.
            topas_exe: path to the Topas command-line executable (tc.exe).
            make_plot_calibration: whether to plot the calibration fit once it
                                   completes.
            working_directory: directory used for refinement inputs/outputs.
            calibration_working_directory: directory used for the calibration
                                           refinement; defaults to working_directory +
                                           "\\calibration" if not given.
            x_axis_plotting: x-axis quantity for the calibration plot: "two_theta", "d",
                             or "Q".
            x_range_plotting: [min, max] x-axis range to restrict the calibration plot
                              to, or None.
            pixel_width: pixel size in microns, x-direction.
            pixel_height: pixel size in microns, y-direction.
            xye_datafile_skiprows: number of metadata header lines to skip when reading
                                   .xye files.

        Raises:
            ValueError: if any argument fails the type/range checks above, if
                        topas_exe does not exist, or if its path does not end in
                        "tc.exe".
            Exception: if the initial LaB6 calibration (run via run_calibration) fails
                       with a refined Rwp above 10.
        """

        # check inputs
        if not isinstance(xye_datafile_skiprows,int):
            raise ValueError("xye_datafile_skiprows must be an integer")
        if calibrant_cap_diameter is not None and not isinstance(calibrant_cap_diameter,(int,float)):
            raise ValueError("calibrant_cap_diameter must be a number in mm")
        if not isinstance(energy,(int,float)):
            raise ValueError("Energy must be a number in keV")
        if not 1<energy<100:
            raise ValueError("Energy must be a number in keV")
        if not isinstance(topas_exe,str):
            raise ValueError("Topas executable path must be a string")
        if not os.path.exists(topas_exe):
            raise ValueError("Topas executable does not exist at {}".format(topas_exe))
        if topas_exe[-6:] != "tc.exe":
            raise ValueError("Topas executable must be tc.exe")
        if not isinstance(make_plot_calibration,bool):
            raise ValueError("make_plot_calibration must be a boolean")
        if not isinstance(working_directory,str):
            raise ValueError("Working directory must be a string")
        if calibration_working_directory is not None:
            if not isinstance(calibration_working_directory,str):
                raise ValueError("calibration_working_directory must be a string")
        if not isinstance(x_axis_plotting,str):
            raise ValueError("x_axis_plotting must be a string")
        if x_axis_plotting not in ["two_theta","d","Q"]:
            raise ValueError("x_axis_plotting must be 'two_theta', 'd', or 'Q'")
        if x_range_plotting is not None:
            if not isinstance(x_range_plotting,list):
                raise ValueError("x_range_plotting must be a list")
            if len(x_range_plotting) != 2:
                raise ValueError("x_range_plotting must have two elements")
            if not x_range_plotting[0] < x_range_plotting[1]:
                raise ValueError("x_range_plotting must be in ascending order")
        if not isinstance(pixel_width,(int,float)) or not isinstance(pixel_height,(int,float)):
            raise ValueError("pixel_width and pixel_height must be numbers")

        # set calibration working directory
        if calibration_working_directory is None:
            calibration_working_directory = working_directory + "\\calibration"

        # check directories exist
        if not os.path.exists(working_directory):
            os.mkdir(working_directory)
        if not os.path.exists(calibration_working_directory):
            os.mkdir(calibration_working_directory)

        # save attributes
        self.calibrant_path = calibrant_path
        self.calibrant_type = calibrant_type  
        self.wavelength = 12.398419739640716 / energy # in Angstroms, assuming energy in keV
        self.calibrant_cap_diameter = calibrant_cap_diameter
        self.topas_exe = topas_exe
        self.working_directory = working_directory
        if calibration_working_directory is None:
            self.calibration_directory = working_directory
        else:
            self.calibration_directory = calibration_working_directory
        self.xye_datafile_skiprows = xye_datafile_skiprows

        # run the calibration
        self.run_calibration(
            makeplot=make_plot_calibration,
            x_axis_plotting=x_axis_plotting,
            x_range_plotting=x_range_plotting,
        )

        # set pixel dimensions
        self.pixel_width = pixel_width
        self.pixel_height = pixel_height

        # set start time parameter
        self.engine_initiation_time = datetime.datetime.now()
        self.current_automation_start_time = None

    def __run_subprocess(self,command):
        """
        Run command (a Topas invocation string) as a blocking subprocess call.

        Args:
            command: full command line to execute.

        Returns:
            None.
        """

        _ = subprocess.call(command)
    
    def __basic_line_editing_method(
            self,
            lines,
            refinement_type,
            data_path,
            sample_name,
            method_args,
        ):
        """
        Default line_editing_method for run_refinement_from_template: fills in the data
        path, wavelength, and TCHZ peakshape parameters in a Topas .inp template,
        without touching any phase #define/#ifdef blocks. Used for the LaB6 calibration
        refinement; see __SOEC_line_editing_method for the SOEC version that also
        toggles which candidate phases are active.

        Args:
            lines: raw lines read from the .inp template.
            refinement_type: "calibration" or "analysis"; controls whether the
                             wavelength and TCHZ terms are refined (@) or held fixed.
            data_path: path to the .xye data file to insert into the "xdd" line.
            sample_name: sample name used to namespace the Rietveld_Tics_2th/plot output
                         filenames.
            method_args: optional dict with an optional "capillary_diameter" key.

        Returns:
            list of str - the edited lines, ready to be written to the new .inp file.

        Raises:
            AssertionError: if lines or method_args are malformed (see checks above).
        """

        # check inputs
        assert isinstance(lines,list), "Lines must be a list"
        assert all([isinstance(line,str) for line in lines]), "Lines must be a list of strings"
        assert method_args is None or isinstance(method_args,dict), "method args must be None or dict"
        if isinstance(method_args,dict):
            assert len(method_args.keys()) <= 1, "method args must have one or fewer keys"
            assert "capillary_diameter" in method_args.keys() or len(method_args.keys()) == 0, "method args must have key 'capillary_diameter' or be empty"
        
        # run code
        new_lines = []
        is_in_TCHZ_lines = False
        for line in lines:

            if "Rietveld_Tics_2th" in line:
                line = line.replace(
                    "Rietveld_Tics_2th(",
                    "Rietveld_Tics_2th({}_".format(sample_name)
                )
            
            if (
                "prm !capdia" in line 
                and "capillary_diameter" in method_args.keys() 
                and method_args["capillary_diameter"] is not None
            ):
                line = "prm !capdia  {} 'capillary diameter in mm\n".format(method_args["capillary_diameter"])
            
            if is_in_TCHZ_lines:
                if line.strip()[0] in [")","}"]:
                    is_in_TCHZ_lines = False
            
            if is_in_TCHZ_lines:
                term = line.replace("!","").strip().split(",")[0]
                assert term in ["pku","pkv","pkw","pkz","pky","pkx"], "TCHZ term {} not recognized".format(term)
                if term == "pkx":
                    line_end = ""
                else: 
                    line_end = "," 
                if line.strip()[-1] == ")":
                    line_end = line_end + ")"
                else: 
                    line_end = line_end + ""
                if refinement_type=="calibration":
                    line_start=""
                else:
                    line_start="!"
                if refinement_type=="calibration":
                    current_param = 0.0
                else:
                    current_param = self.TCHZ_peak_params[term]
                line = "\t\t{}{},{}{}\n".format(
                    line_start,
                    term,
                    str(current_param),
                    line_end
                )

            if "xdd INPUT_FILE" in line:
                line = "xdd \"{}\"\n".format(data_path)
            if (len(line.strip()) > 0) and (line.strip().split()[0] == "la"):
                if refinement_type=="calibration":
                    refine_wavelength="@"
                else:
                    refine_wavelength=""
                line = "\t\tla  1 lo  {}  {} lh  0.002\n".format(
                    refine_wavelength,
                    self.wavelength
                )
            if "Rietveld_Plot(Rietveld_plot.xyd)" in line:
                line = line.replace(
                    "Rietveld_plot.xyd","{}_{}.xyd".format(sample_name,refinement_type)
                )
                if line.strip()[0] == "'":
                    line = line[1:]
            if "TCHZ_Peak_Type" in line and "pku" not in line:
                is_in_TCHZ_lines = True
            new_lines.append(line)

        return new_lines
    
    def run_refinement_from_template(
            self,
            refinement_type,
            sample_name,
            sample_type,
            data_path,
            template_path=global_template_directory,
            line_editing_method=None,
            method_args=None,
            working_directory=None,
            capillary_diameter=None,
        ):
        """
        Write a new Topas .inp file from the sample_type/refinement_type template
        (applying line_editing_method to fill in the data path, active phases, and any
        other per-sample edits), then run it through Topas.

        Args:
            refinement_type: "calibration" or "analysis".
            sample_name: name used for the generated .inp file and Topas outputs.
            sample_type: template family, e.g. "LaB6" or "SOEC"; selects
                         "<sample_type>_<refinement_type>.inp" as the template.
            data_path: path to the .xye data file to refine.
            template_path: directory containing the .inp templates; defaults to
                           global_template_directory.
            line_editing_method: callback used to edit the template lines; defaults to
                                 __basic_line_editing_method.
            method_args: passed straight through to line_editing_method.
            working_directory: output directory; defaults to self.calibration_directory
                               for calibrations or self.working_directory otherwise.
            capillary_diameter: capillary diameter in mm, passed to line_editing_method
                                where relevant.

        Returns:
            str - path to the generated .inp file.

        Raises:
            ValueError: if refinement_type, sample_name, sample_type, data_path, or
                        capillary_diameter has an invalid type or value, or if data_path
                        does not exist.
            AssertionError: if the resolved template file
                            (template_path/sample_type_refinement_type.inp) does not
                            exist.
        """

        # determine working directory 
        if working_directory is None:
            if refinement_type == "calibration":
                working_directory = self.calibration_directory
            else:
                working_directory = self.working_directory
        
        # check inputs
        if capillary_diameter is not None and not isinstance(capillary_diameter,(int,float)):
            raise ValueError("capillary_diameter must be a number in mm")
        if not isinstance(refinement_type,str):
            raise ValueError("Refinement type must be a string")
        if refinement_type not in ["calibration","analysis"]:
            raise ValueError("Refinement type must be 'calibration' or 'analysis'")
        if not isinstance(sample_name,str):
            raise ValueError("Sample name must be a string")
        if not isinstance(sample_type,str):
            raise ValueError("Sample name must be a string")
        if not isinstance(data_path,str):
            raise ValueError("Data path must be a string")
        if not os.path.exists(data_path):
            raise ValueError("Data path does not exist")
        if line_editing_method is None:
            line_editing_method = self.__basic_line_editing_method
        if working_directory is not None:
            if not isinstance(working_directory,str):
                raise ValueError("Working directory must be a string")
            if not os.path.exists(working_directory):
                os.mkdir(working_directory)
        
        # write input file
        template = "{}/{}_{}.inp".format(template_path,sample_type,refinement_type)
        assert os.path.exists(template), "Template {} does not exist".format(template)
        f = open(template,"r")
        lines = f.readlines()
        f.close()
        filename = "{}/{}.inp".format(working_directory,sample_name)
        f_new = open(filename,"w")
        f_new.write(
"""'{} {} input file
'Input file generated on {} UTC ({} local time)
'Generated by {}
'Using Python script written by Liam Nagle-Cocco (lnc@stanford.edu)
""".format(
                sample_name,refinement_type,
                datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                os.getlogin()
            )
        )
        new_lines = line_editing_method(
            lines,
            refinement_type,
            data_path,
            sample_name,
            method_args,
        )
        for line in new_lines:
            f_new.write(line)
        f_new.close() 

        command = "%s \"%s\"" % (self.topas_exe, filename)

        print("Running {} for {}".format(refinement_type,sample_name))
        print("Command executed is %s" % (command))

        # run the refinement
        self.__run_subprocess(command)

        return filename
    
    def run_refinement_from_outfile(
            self,
            out_file,
            phases_to_include,
            sample_name,
            working_directory=None,
        ):
        """
        Re-run Topas starting from a previous refinement's .out file rather than a fresh
        .inp template, toggling only the #define lines for phases_to_include and leaving
        everything else - refined parameter values, background, etc. - as Topas last
        left it. Used to add or remove a candidate phase without re-refining everything
        from scratch, e.g. from __check_new_phase_improves_fit.

        Args:
            out_file: path to the previous refinement's .out file.
            phases_to_include: phase names whose #define line should be active in the
                               resulting .inp file.
            sample_name: sample name, used only in the printed log message.
            working_directory: directory the .out file lives in; defaults to
                               self.working_directory.

        Returns:
            None.

        Raises:
            ValueError: if out_file or phases_to_include has an invalid type, out_file
                        does not exist or is not a .out file, phases_to_include contains
                        duplicates, or the .inp file matching out_file does not exist.
            Exception: if working_directory does not exist, or a #define line has
                       unexpected formatting.
        """

        # determine working directory 
        if working_directory is None:
            working_directory = self.working_directory
        
        # check inputs
        if not isinstance(out_file,str):
            raise ValueError("out_file must be a string")
        if not out_file.endswith(".out"):
            raise ValueError("out_file must be a .out file but is {}".format(out_file))
        if not os.path.exists(out_file):
            raise ValueError("out_file does not exist: {}".format(out_file))
        if working_directory is not None:
            if not isinstance(working_directory,str):
                raise ValueError("Working directory must be a string")
            if not os.path.exists(working_directory):
                raise Exception("out_file does not exist.")
        if not isinstance(phases_to_include,list):
            raise ValueError("phases_to_include must be a list")
        if not all([isinstance(i,str) for i in phases_to_include]):
            raise ValueError(
                "phases_to_include must be a list of strings, but is {} of type {}".format(
                    phases_to_include,
                    [type(i) for i in phases_to_include]
                )
            )
        if not len(phases_to_include) == len(set(phases_to_include)):
            raise ValueError(f"Error: duplicates in {phases_to_include}")
        
        # name .inp file
        inp_file = out_file.replace(".out",".inp")
        if not os.path.exists(inp_file):
            raise ValueError("Expected .inp file {} (matching out_file) does not exist".format(inp_file))

        # read .out file
        f_out = open(out_file,"r")
        old_lines = f_out.readlines()
        f_out.close()

        # create new .inp file
        os.remove(inp_file)
        assert not os.path.exists(inp_file), "Error: failed to remove old .inp file"
        f_inp = open(inp_file,"w")
        for line in old_lines:
            if "#define" in line:
                if line.strip()[0] == "'":
                    if line.strip().split()[1] in phases_to_include:
                        line = line[1:]
                elif line.strip()[0] == "#":
                    if line.strip().split()[1] not in phases_to_include:
                        line = "'"+line
                else:
                    raise Exception("Unexpected behaviour.")

            f_inp.write(line)

        f_inp.close() 

        # run the refinement
        print("Running refinement for {} with previously-run .out file.".format(sample_name))
        print("Command executed is %s %s" % (self.topas_exe, inp_file))

        command = "%s %s" % (self.topas_exe, inp_file)

        self.__run_subprocess(command)

    def __plot_fit(
            self,
            filename,
            tickfiles,
            x_axis="Q",
            rwp=None,
            gof=None,
            legend=None,
            x_range=None,
            file_output_name_ending="",
            weight_percent_dict=None,
            image_file_types=["svg","png"],
        ):
        """
        Plot a single Rietveld/Pawley fit (observed, calculated and difference curves)
        alongside phase tick marks, and save it to disk. x_range restricts the plot to
        part of the pattern; weight_percent_dict, if supplied, annotates each phase's
        legend entry with its refined weight percent.

        Args:
            filename: .xyd file to plot (observed/calculated/difference columns).
            tickfiles: .ticks files, one per phase; sorted before plotting for a
                       consistent order.
            x_axis: x-axis quantity: "two_theta", "d", or "Q".
            rwp: refined Rwp, annotated on the plot if given.
            gof: refined goodness-of-fit, annotated on the plot if given.
            legend: legend labels, one per tickfile; auto-generated from
                    filenames/weight_percent_dict if None.
            x_range: [min, max] x-axis range to crop the plot to, or None.
            file_output_name_ending: suffix appended to the saved image filename, e.g.
                                     to distinguish multiple x_range crops of the same
                                     fit.
            weight_percent_dict: maps phase name to refined weight percent; used to
                                 annotate legend entries.
            image_file_types: image formats to save, any of "svg"/"png".

        Returns:
            None (saves image files to the working directory and closes the figure).

        Raises:
            ValueError: if image_file_types or file_output_name_ending is invalid.
            AssertionError: if filename, tickfiles, rwp, gof, x_axis,
                            weight_percent_dict, or legend fails validation, e.g. if
                            filename or a tickfile does not exist on disk.
            Exception: if weight_percent_dict is given but has no entry for a non-Pawley
                       phase that appears in tickfiles.
        """

        # determine working directory from filename
        if filename[-16:] == "_calibration.xyd":
            working_directory = self.calibration_directory
        else:
            working_directory = self.working_directory

        # check inputs
        if not isinstance(image_file_types,list):
            raise ValueError("image_file_types must be list")
        for file_type in image_file_types:
            if not isinstance(file_type,str):
                raise ValueError("file_type must be string")
            if not file_type in ["svg","png"]:
                raise ValueError("file_type must be svg or png.")
        if not isinstance(file_output_name_ending,str):
            raise ValueError("File output name ending must be a string")
        if rwp is not None:
            assert isinstance(rwp,float), "Rwp must be a float"
            assert rwp > 0, "Rwp must be positive"
        if gof is not None:
            assert isinstance(gof,float), "gof must be a float"
            assert gof > 0, "gof must be positive"
        assert isinstance(filename,str), "Filename must be a string"
        assert isinstance(x_axis,str), "x_axis must be a string"
        assert x_axis in ["two_theta","d","Q"], "x_axis must be 'two_theta', 'd', or 'Q'"
        assert os.path.exists(
            "{}/{}".format(working_directory,filename)
        ), "Filename {} does not exist at path {}".format(filename,working_directory)
        assert isinstance(tickfiles,list), "Tickfiles must be a list"
        for tickfile in tickfiles:
            assert os.path.exists(
                "{}/{}".format(working_directory,tickfile)
        ), "Tickfile {} does not exist".format(tickfile)
        if weight_percent_dict is not None:
            assert isinstance(weight_percent_dict,dict), "weight_percent_dict must be a dictionary"
            for key in weight_percent_dict.keys():
                assert isinstance(key,str), "Keys of weight_percent_dict must be strings"
                assert isinstance(weight_percent_dict[key],float), "Values of weight_percent_dict must be floats"
                assert weight_percent_dict[key] >= 0, "Values of weight_percent_dict must be non-negative"
        if legend is not None:
            assert isinstance(legend,list), "Legend must be a list"
            assert len(legend) == len(tickfiles), "Legend must be same length as tickfiles"
            for leg in legend:
                assert isinstance(leg,str), "Legend must be a list of strings"
        
        # sort tickfiles (so they always appear in consistent order)
        tickfiles.sort()

        # define tick colors
        tick_colors = {
            "CoFe3O4_phase": "b",
            "Co3O4_phase": "g",
            "Fe3O4_phase": "r",
            "rhombo_LSCF": "c",
            "cubic_LSCF": "m",
            "GDC_phase": "y",
            "LaB6" : "tab:orange",
            "tetragonal_YSZ_phase": "tab:purple",
            "Co_Fe_rocksalt_phase": "tab:purple", # will never coexist with tetragonal YSZ, so can use same color
            "NiO_phase": "tab:brown",
            "SrCrO4_phase": "tab:gray",
            "SrZrO3_cubic_phase": "tab:pink",
            "Pt_phase" : "k",
            "Ag_phase" : "k",
            "Pt_Pawley" : "k",
            "Ag_Pawley" : "k",
            "cubic_YSZ_phase": "tab:olive",
            "Ni_phase": "tab:cyan",
            "NiO_phase": "tab:brown",
        }
        
        # generate legend
        if legend is None:
            min_char = len(filename.replace("analysis.xyd","").replace("calibration.xyd",""))
            if weight_percent_dict is None:
                legend = [
                    tickfile.replace(
                        ".ticks",""
                    )[min_char:]
                    for tickfile in tickfiles
                ]
            elif weight_percent_dict is not None: 
                legend = []
                for tickfile in tickfiles:
                    local_phase_name = tickfile.replace(
                        ".ticks",""
                    )[min_char:]
                    if local_phase_name in weight_percent_dict.keys():
                        legend.append("{} ({:.2f}%)".format(
                            local_phase_name.replace("CoFe","(Co,Fe)").replace("Co_Fe","(Co,Fe)").replace("_"," ").replace("3O4","$_3$O$_4$"),
                            weight_percent_dict[local_phase_name])
                        )
                    else:
                        if not (
                            "pawley" in local_phase_name or
                            "Pawley" in local_phase_name
                        ):
                            raise Exception(
                                "No weight percent for phase {}".format(
                                    local_phase_name
                                )
                            )
                        else:
                            local_phase_name = local_phase_name.replace("_pawley","").replace("_Pawley","").strip()
                            legend.append(
                                "{} (Pawley)".format(local_phase_name,)
                            )

        # load Rietveld data
        fig, ax = plt.subplots()
        data = np.loadtxt("{}/{}".format(working_directory,filename))
        two_theta = data[:,0]
        y_exp = data[:,1]
        y_calc = data[:,2]
        y_diff = data[:,3]

        # determine x axis
        if x_axis == "two_theta":
            x = two_theta
            xlabel = r"$2\theta$ (°)"
        elif x_axis == "d":
            x = 0.5 * self.wavelength / np.sin(two_theta * np.pi / 360)
            xlabel = r"$d$ (Å)"
        elif x_axis == "Q":
            x = 4 * np.pi * np.sin(two_theta * np.pi / 360) / self.wavelength
            xlabel = r"$Q$ (Å$^{-1}$)"
        
        # crop data
        if x_range is not None:
            index = 0
            for x_val in x:
                if x_range[0] <= x_val <= x_range[1]:
                    index += 1
                else:
                    x = np.delete(x,index)
                    y_diff = np.delete(y_diff,index)
                    y_calc = np.delete(y_calc,index)
                    y_exp = np.delete(y_exp,index)

        # plot data
        ax.plot(x,y_exp,'.')
        ax.plot(x,y_calc,'-')
        ax.plot(x,y_diff-0.03*max(y_exp.tolist() + y_calc.tolist()),'-')
        
        for index in range(0,len(tickfiles)):
            tickfile = tickfiles[index]
            data = np.loadtxt("{}/{}".format(working_directory,tickfile))
            angles = data[:,0]
            if x_axis == "two_theta":
                x_tick = angles
            elif x_axis == "d": 
                x_tick = 0.5 * self.wavelength / np.sin(angles * np.pi / 360)
            elif x_axis == "Q": 
                x_tick = 4 * np.pi * np.sin(angles * np.pi / 360) / self.wavelength
            
            local_phase_name = tickfile.replace(
                ".ticks",""
            )[min_char:]

            try:
                tick_color = tick_colors[local_phase_name]
            except:
                warnings.warn(
                    "Missing tick color for {} from {}".format(local_phase_name,tickfile)
                )
                tick_color = None # just in case I forgot to add a phase to tick_colors, stop it crashing

            ax.plot(
                x_tick,
                (
                    np.ones(len(data[:,0]) ) 
                    * -0.06 * (1+index) * max(y_exp.tolist() + y_calc.tolist())
                ),
                label=legend[index],
                marker="|",
                linewidth=0,
                color=tick_color,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Intensity (arb. units)")
        if len(tickfiles) > 0:
            ax.legend(frameon=False)
        if x_range is not None:
            ax.set_xlim(x_range[0],x_range[1])

        output_text = "λ = {:.5f} Å".format(self.wavelength)
        if rwp is not None:
            output_text = output_text + "\nRwp = {:.3f}".format(rwp)
        if gof is not None:
            output_text = output_text + "\nGOF = {:.3f}".format(gof)
        ax.text(
            x[int(len(x)/2)],
            0.45*max(y_exp.tolist() + y_calc.tolist()),
            output_text,
        )
        for file_type in image_file_types:
            fig.savefig(
                "{}/{}_fit_{}{}.{}".format(
                    working_directory,
                    filename.replace(".xyd",""),
                    x_axis.replace("two_theta","tt"),
                    file_output_name_ending,
                    file_type,
                ),
                transparent=(file_type != "png"),
                bbox_inches="tight"
            )

        plt.close(fig)

    def run_calibration(
            self,
            calibrant_path=None,
            calibrant_type=None,
            makeplot=True,
            x_axis_plotting="two_theta",
            x_range_plotting=None,
            calibrant_cap_diameter=None,
        ):
        """
        Refine the LaB6 calibration standard to fix the wavelength and instrumental
        peakshape (TCHZ pseudo-Voigt) parameters used by every later SOEC refinement.
        Called automatically from __init__; only call this directly to re-calibrate with
        different settings.

        Args:
            calibrant_path: path to the calibrant .xye file; defaults to
                            self.calibrant_path.
            calibrant_type: calibrant identifier; defaults to self.calibrant_type; only
                            "LaB6" is supported.
            makeplot: whether to plot the calibration fit.
            x_axis_plotting: x-axis quantity for the plot.
            x_range_plotting: x-axis range to restrict the plot to, or None.
            calibrant_cap_diameter: capillary diameter in mm; defaults to
                                    self.calibrant_cap_diameter.

        Returns:
            None (sets self.wavelength and self.TCHZ_peak_params from the refined
            values).

        Raises:
            ValueError: if any argument is an invalid type/value, or the calibrant file
                        doesn't exist or isn't a .xye file.
            Exception: if the refined Rwp exceeds 10 (treated as a failed calibration).
        """
        
        # load arguments
        if calibrant_type is None:
            calibrant_type = self.calibrant_type
        if calibrant_path is None:   
            calibrant_path = self.calibrant_path
        if calibrant_cap_diameter is None:
            calibrant_cap_diameter = self.calibrant_cap_diameter

        # check inputs
        if not isinstance(makeplot,bool):
            raise ValueError("Makeplot must be a boolean")
        if not isinstance(calibrant_path,str):
            raise ValueError("Please provide a path to the calibrant file")
        if not isinstance(calibrant_type,str):
            raise ValueError("Please provide a calibrant type")
        if calibrant_type not in ["LaB6"]:
            raise ValueError("Calibrant option not coded for {}".format(calibrant_type))
        if not os.path.exists(calibrant_path):
            raise ValueError("Calibrant file does not exist at path: {}".format(calibrant_path))
        if calibrant_path[-4:] != ".xye":
            raise ValueError("Calibrant file must be a .xye file")
        if calibrant_cap_diameter is not None and not isinstance(calibrant_cap_diameter,(int,float)):
            raise ValueError("calibrant_cap_diameter must be a number in mm")
        if not isinstance(x_axis_plotting,str):
            raise ValueError("x_axis_plotting must be a string")
        if x_axis_plotting not in ["two_theta","d","Q"]:
            raise ValueError("x_axis_plotting must be 'two_theta', 'd', or 'Q'")
        if x_range_plotting is not None:
            if not isinstance(x_range_plotting,list):
                raise ValueError("x_range_plotting must be a list")
            if len(x_range_plotting) != 2:
                raise ValueError("x_range_plotting must have two elements")
            if not x_range_plotting[0] < x_range_plotting[1]:
                raise ValueError("x_range_plotting must be in ascending order")

        # run calibration
        filename_inp = self.run_refinement_from_template(
            "calibration",
            sample_name=calibrant_type,
            sample_type=calibrant_type,
            data_path=calibrant_path,
            line_editing_method=self.__basic_line_editing_method,
            method_args = {"capillary_diameter": calibrant_cap_diameter},
        )
        filename_out = filename_inp.replace(".inp",".out")

        # read output file
        f_out = open(filename_out,"r")
        text = f_out.read()
        f_out.close()

        # load details from refinement
        rwp = float( re.findall("r_wp  [0-9.]*",text)[0].split()[1] )
        self.wavelength = float( re.findall("la  1 lo  @  [0-9.]*",text)[0].split()[-1] )
        self.TCHZ_peak_params = {}
        for param_name in ["pku","pkv","pkw","pkz","pky","pkx"]:
            num = float( 
                re.findall("{},[ -]*[0-9.]*".format(param_name),text)[0].split(",")[1].strip() 
            )
            self.TCHZ_peak_params[param_name] = num

        # check if calibration was successful
        if rwp > 10:
            raise Exception("Calibration failed with Rwp = {}".format(rwp))
        elif rwp > 5:
            warnings.warn("Calibration has high Rwp = {}".format(rwp))
        
        if makeplot:
            self.__plot_fit(
                "{}_calibration.xyd".format(calibrant_type),
                ["{}_{}.ticks".format(calibrant_type,calibrant_type)],
                rwp=rwp,
                x_axis=x_axis_plotting,
                x_range=x_range_plotting,
            )
    
    def __SOEC_line_editing_method(
            self,
            lines,
            refinement_type,
            data_path,
            sample_name,
            method_args, #[phases_to_include,starting_LPs,background_params,refine_zero_error,starting_zero_error]
        ):
        """
        line_editing_method for SOEC refinements: edits a Topas .inp template so that
        only the phases in method_args["phases_to_include"] are active. Each candidate
        phase in the template is wrapped in a '#define <phase> / #ifdef <phase> ...
        #endif block, commented out by default; this method uncomments the #define line
        for exactly the requested phases (see the repository README for a walkthrough of
        this mechanism). Also injects starting lattice parameters, a fixed background
        polynomial, and the zero-error handling used by the automated protocol.

        Args:
            lines: raw lines read from the SOEC .inp template or .out file.
            refinement_type: "calibration" or "analysis"; controls whether
                             wavelength/TCHZ terms are refined.
            data_path: path to the .xye data file.
            sample_name: sample name used to namespace output filenames.
            method_args: dict with required key "phases_to_include", and optional keys
                         "starting_LPs", "background_params", "refine_zero_error",
                         "starting_zero_error".

        Returns:
            list of str - the edited lines.

        Raises:
            AssertionError / Exception / ValueError: if method_args is missing the
                                                     required "phases_to_include" key,
                                                     has other unexpected keys, or has
                                                     malformed values (see checks at the
                                                     top of the method).
        """

        # check inputs
        assert isinstance(lines,list), "Lines must be a list"
        assert all([isinstance(line,str) for line in lines]), "Lines must be a list of strings"
        assert isinstance(method_args,dict), "method args must be list"
        assert "phases_to_include" in method_args.keys(), "method_args must include key 'phases_to_include'"
        if not all([key in ["phases_to_include","background_params","starting_LPs","refine_zero_error","starting_zero_error"] for key in method_args.keys()]):
            raise Exception(
                "All keys in method args must be in {} but contains: {}".format(
                    ["phases_to_include","background_params","starting_LPs","refine_zero_error","starting_zero_error"],
                    method_args.keys()
                )
            )
        if "refine_zero_error" in method_args.keys():
            assert isinstance(method_args["refine_zero_error"],bool), "refine_zero_error must be a boolean"
        if not all([isinstance(phase,str) for phase in method_args["phases_to_include"]]):
            raise ValueError(
                "phases_to_include must be a list of strings, but is {} of type {}".format(
                    method_args["phases_to_include"],
                    [type(i) for i in method_args["phases_to_include"]]
                )
            )
        if method_args["starting_LPs"] is not None:
            assert isinstance(method_args["starting_LPs"],dict), "starting_LPs must be a dictionary"
            for key in method_args["starting_LPs"].keys():
                assert isinstance(key,str), "Keys of starting_LPs must be strings"
                assert isinstance(method_args["starting_LPs"][key],float), "Values of starting_LPs must be floats"
                assert method_args["starting_LPs"][key] > 0, "Values of starting_LPs must be positive"
                if not key in method_args["phases_to_include"]:
                    warnings.warn(
                        f"Keys of method_args[\"starting_LPs\"] must be in method_args[\"phases_to_include\"] but {key} is not."
                    )
        if not len(method_args["phases_to_include"]) == len(set(method_args["phases_to_include"])):
            raise ValueError("Error: duplicates in {}".format(method_args["phases_to_include"]))
        
        # run code
        new_lines = []
        current_phase = None
        is_in_background = False
        for line in lines:

            if "Zero_Error(" in line:
                if "refine_zero_error" in method_args.keys():
                    if not method_args["refine_zero_error"]:
                        line = line.replace("@","")

                if "starting_zero_error" in method_args.keys():
                    if method_args["starting_zero_error"] is not None:
                        line = line.replace(
                            "0.0",
                            str(method_args["starting_zero_error"]),
                        )

            if "background_params" in method_args.keys() and method_args["background_params"] is not None:
                
                if is_in_background:
                    if "END_BACKGROUND_DEFINITION" in line:
                        is_in_background = False
                    else: 
                        continue
                    
                if "START_BACKGROUND_DEFINITION" in line:
                    is_in_background = True
                    line = line + "\n\tbkg @ {}\n".format(method_args["background_params"][0])
                    for param in method_args["background_params"][1:]:
                        line = line + "\t\t{}\n".format(param)

            # phases are switched on by uncommenting their '#define <phase>' line;
            # anything left commented out keeps its #ifdef <phase> ... #endif block
            # inactive, so only phases_to_include end up in the refinement
            if "#define" in line:
                for phase in method_args["phases_to_include"]:
                    if re.search(rf"(?<=\s){re.escape(phase)}",line):
                        line = "#define {}\n".format(phase)
            
            if "#ifdef" in line:
                phases_to_check = method_args["phases_to_include"]
                if "starting_LPs" in method_args.keys() and isinstance(method_args["starting_LPs"],dict):
                    phases_to_check = phases_to_check + list(method_args["starting_LPs"].keys())
                for phase in phases_to_check:
                    if re.search(rf"(?<=\s){re.escape(phase)}",line):
                        current_phase = phase
            
            if "#endif" in line:
                current_phase = None
            
            if (
                current_phase is not None 
                and "starting_LPs" in method_args.keys() 
                and method_args["starting_LPs"] is not None
            ):
                if current_phase in method_args["starting_LPs"].keys():
                    if "Cubic(" in line:
                        line = "\t\tCubic( abc_{} {} min {} max {})\n".format(
                            current_phase.replace(" ","_"),
                            method_args["starting_LPs"][current_phase],
                            method_args["starting_LPs"][current_phase] * 0.998,
                            method_args["starting_LPs"][current_phase] * 1.002
                        )

            if "Rietveld_Tics_2th" in line:
                line = line.replace(
                    "Rietveld_Tics_2th(",
                    "Rietveld_Tics_2th({}_".format(sample_name)
                )
            
            if any([i in line for i in ["pku","pkv","pkw","pkz","pky","pkx"]]):
                line_parts = line.strip().split()
                if line_parts[0] == "prm" and line_parts[1].replace("!","") in ["pku","pkv","pkw","pkz","pky","pkx"]:
                    if refinement_type=="calibration":
                        line_start=""
                    else:
                        line_start="!"
                    if refinement_type=="calibration":
                        current_param = 0.0
                    else:
                        current_param = self.TCHZ_peak_params[line_parts[1].replace("!","")]
                    line = "\t\tprm {}{} {}\n".format(
                        line_start,
                        line_parts[1].replace("!","") ,
                        str(current_param),
                    )

            if "xdd INPUT_FILE" in line:
                line = "xdd \"{}\"\n".format(data_path)
            if (len(line.strip()) > 0) and (line.strip().split()[0] == "la"):
                if refinement_type=="calibration":
                    refine_wavelength="@"
                else:
                    refine_wavelength=""
                line = "\t\tla  1 lo  {}  {} lh  0.002\n".format(
                    refine_wavelength,
                    self.wavelength
                )
            if "Rietveld_Plot(Rietveld_plot.xyd)" in line:
                line = line.replace(
                    "Rietveld_plot.xyd","{}_{}.xyd".format(sample_name,refinement_type)
                )
                if line.strip()[0] == "'":
                    line = line[1:]
            new_lines.append(line)

        return new_lines
    
    def clear_working_directory(self,include_directory=False,include_log_file=False):
        """
        Delete refinement output files (keeping .log files unless include_log_file) from
        the current working directory, and optionally remove the directory itself. Used
        between refinement attempts during automated phase testing so that stale
        .out/.inp files from a previous attempt aren't picked up.

        Args:
            include_directory: if True, also remove the working directory itself (unless
                               it is the global default working directory).
            include_log_file: if True, also delete .log files (normally kept).

        Returns:
            None.

        Raises:
            AssertionError: if self.working_directory is, or is contained in, the
                            template or raw-data directory - a guard against deleting
                            source files.
        """

        assert all([self.working_directory not in path for path in [global_template_directory,global_data_path]]), "Error: it would not be wise to delete all files in this path."

        files = os.listdir(self.working_directory)
        for file in files:
            if include_log_file or ".log" not in file:
                file_path = os.path.join(self.working_directory, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
        
        if include_directory:
            if self.working_directory != global_working_directory:
                try:
                    os.remove(self.working_directory)
                except: 
                    warnings.warn("Warning: failed to delete temporary working directory.")
            else:
                warnings.warn("Must not delete global working directory!")
    
    def __integrate_Chebyshev_background(self,two_theta,background_params):
        """
        Note this evaluates the area under the Chebyshev polynomial background
        but first it sets the range to be between -1 and 1.

        Topas evaluates the polynomial between -1 and +1 
        See the word straight from Alan Coelho: 
        https://topas.awh.durham.ac.uk/doku.php?id=background_polynomial&s[]=chebyshev

        In order for the background to be wavelength-independent, it should be evaluated
        in Q.
        """

        # convert two_theta to Q
        Q = 4 * np.pi * np.sin(two_theta * np.pi / 360) / self.wavelength

        # Topas evaluates the polynomial between -1 and +1 
        # don't believe me? See the word straight from Alan Coelho: 
        # https://topas.awh.durham.ac.uk/doku.php?id=background_polynomial&s[]=chebyshev
        x = 2*(Q - min(Q))/(max(Q)-min(Q))-1
        cheb_poly_func = np.polynomial.Chebyshev(background_params)
        y_vals = cheb_poly_func(x)

        cheb_integral = cheb_poly_func.integ()
        integrated_background = cheb_integral(1) - cheb_integral(-1)

        return integrated_background

    def __get_background_params(
            self,
            refine_zero_error=False,
            starting_zero_error=0.0,
            f_automation_log = None,
            data_path=global_data_path,
            working_directory = None,
            phases_to_include = [],
            starting_LPs = None,
            background_params = None,
        ):
        """
        Refine a single diffraction pattern with the given candidate phases purely to
        extract a converged Chebyshev background polynomial (read back from the
        _BACKGROUND_DEFINITION section of the .out file). The resulting
        background_params list is then reused as a fixed background in subsequent
        phase-identification refinements, so the background doesn't have to be
        re-refined from scratch at every step.

        Args:
            refine_zero_error: whether to refine the zero-error term.
            starting_zero_error: starting value for the zero-error term.
            f_automation_log: open log file to write progress to, or None.
            data_path: path to the .xye pattern to refine.
            working_directory: output directory; defaults to self.working_directory (and
                               updates it if a value is given explicitly).
            phases_to_include: candidate phases to include in the background-fitting
                               refinement.
            starting_LPs: starting lattice parameters, passed through to the
                          line-editing method.
            background_params: existing background polynomial to seed the refinement, if
                               any.

        Returns:
            list of float - the refined Chebyshev background coefficients.
        """

        # write to log
        if f_automation_log is not None:
            f_automation_log.write(
                "\nGenerating a set of background polynomials using starting phases: {}.\n".format(phases_to_include)
            )

        # set working directory
        if working_directory is None:
            working_directory = self.working_directory
        else:
            self.working_directory = working_directory

        # run refinement
        sample_name = data_path.replace("/","\\").split("\\")[-1].replace(".xye","")
        filename_inp = self.run_refinement_from_template(
            "analysis",
            sample_name=sample_name,
            sample_type="SOEC",
            data_path=data_path,
            line_editing_method=self.__SOEC_line_editing_method,
            method_args={
                "phases_to_include":phases_to_include,
                "starting_LPs":starting_LPs,
                "background_params":background_params,
                "refine_zero_error":refine_zero_error,
                "starting_zero_error":starting_zero_error,
            },
            working_directory=working_directory,
        )
        filename_out = filename_inp.replace(".inp",".out")

        # read output file
        f = open(filename_out,"r")
        text = f.read()
        f.close()
        self.clear_working_directory()
        lines = text.split("_BACKGROUND_DEFINITION")[1]
        isolated_lines = lines.replace("'","").replace("END","").replace("FINISH","").replace("@","").replace("bkg","")
        params = [float(i.split("`_")[0]) for i in isolated_lines.split()]

        return params

    def run_SOEC_refinement(
            self,
            data_path=global_data_path,
            phases_to_include=["rhombo_LSCF","GDC_phase"],
            makeplot=True,
            working_directory = None,
            x_axis_plotting="two_theta",
            x_range_plotting=None,
            extensive_plot_outputs=False,
            set_starting_LPs=None,
            return_metrics=False,
            clear_directory_after_run=False,
            check_starting_LP_keys_in_phases_to_include = True,
            background_params = None,
            use_outfile = False,
            out_file = None,
            refine_zero_error = False,
            starting_zero_error=0.0,
        ):
        """
        Run a single Rietveld/Pawley refinement of one diffraction pattern with a given
        set of candidate phases, either from scratch (use_outfile=False, the default) or
        by editing a previous refinement's .out file to add/remove phases
        (use_outfile=True, via run_refinement_from_outfile). Reads the refined Rwp,
        goodness-of-fit and phase weight percentages back from the resulting .out file,
        optionally plots the fit (makeplot/extensive_plot_outputs), and optionally
        clears the working directory afterwards.

        Args:
            data_path: path to the .xye pattern to refine.
            phases_to_include: candidate phases to activate in the refinement.
            makeplot: whether to plot the resulting fit via make_all_plots.
            working_directory: output directory; defaults to self.working_directory.
            x_axis_plotting: x-axis quantity for plotting.
            x_range_plotting: x-axis range for plotting.
            extensive_plot_outputs: whether to also plot several fixed Q windows;
                                    requires makeplot=True.
            set_starting_LPs: starting lattice parameters per phase.
            return_metrics: if True, return (rwp, gof).
            clear_directory_after_run: if True, delete refinement output files once
                                       metrics are read.
            check_starting_LP_keys_in_phases_to_include: if True, assert every key of
                                                         set_starting_LPs is present in
                                                         phases_to_include.
            background_params: fixed background polynomial coefficients to use, if any.
            use_outfile: if True, re-run from out_file (via run_refinement_from_outfile)
                         instead of the template.
            out_file: previous .out file to re-run from; required if use_outfile is
                      True.
            refine_zero_error: whether to refine the zero-error term.
            starting_zero_error: starting value for the zero-error term.

        Returns:
            tuple (rwp, gof) if return_metrics is True; otherwise nothing.

        Raises:
            ValueError / Exception: if any argument is an invalid type/value,
                                    phases_to_include is empty or contains a phase
                                    absent from the template, or extensive_plot_outputs
                                    is requested without makeplot.
            AssertionError: if the refinement fails to produce an output file, or
                            set_starting_LPs/background_params/phases_to_include are
                            malformed.
        """
        
        # check inputs
        if not isinstance(check_starting_LP_keys_in_phases_to_include,bool):
            raise ValueError("check_starting_LP_keys_in_phases_to_include must be a boolean")
        if out_file is not None:
            assert isinstance(out_file,str), "out_file must be a string"
            assert out_file.endswith(".out"), "out_file must be a .out file but is {}".format(out_file)
            if not os.path.exists(out_file):
                out_file = "{}/{}".format(working_directory,out_file).replace("/","\\")
            assert os.path.exists(out_file), "out_file does not exist: {}".format(out_file)
        if not isinstance(use_outfile,bool):
            raise ValueError("use_outfile must be a boolean")
        if not isinstance(return_metrics,bool):
            raise Exception("return_metrics must be boolean")
        if not isinstance(clear_directory_after_run,bool):
            raise Exception("clear_directory_after_run must be boolean")
        if not isinstance(makeplot,bool):
            raise ValueError("Makeplot must be a boolean")
        if not isinstance(data_path,str):
            raise ValueError("Please provide a path to the data file")
        if not os.path.exists(data_path):
            raise ValueError("Data file at {} does not exist".format(data_path))
        if data_path[-4:] != ".xye":
            raise ValueError("Data file must be a .xye file")
        if not isinstance(phases_to_include,list):
            raise ValueError("phases_to_include must be a list")
        if len(phases_to_include) == 0:
            raise ValueError("phases_to_include must have at least one element but it has zero")
        if not all([isinstance(phase,str) for phase in phases_to_include]):
            raise ValueError(
                "phases_to_include must be a list of strings, but is {} of type {}".format(
                    phases_to_include,
                    [type(i) for i in phases_to_include]
                )
            )
        if not isinstance(makeplot,bool):
            raise ValueError("Makeplot must be a boolean")
        if not isinstance(extensive_plot_outputs,bool):
            raise ValueError("extensive_plot_outputs must be a boolean")
        if extensive_plot_outputs and not makeplot:
            raise ValueError("extensive_plot_outputs must be False if makeplot is False")
        if working_directory is not None:
            if not isinstance(working_directory,str):
                raise ValueError("Working directory must be a string")
            if not os.path.exists(working_directory):
                os.mkdir(working_directory)
        if not use_outfile:
            template_file = open("{}/SOEC_analysis.INP".format(global_template_directory),"r")
            full_file_text = template_file.read()
            template_file.close()
        else:
            template_file = open(out_file,"r")
            full_file_text = template_file.read()
            template_file.close()
        for phase in phases_to_include:
            pattern1 = rf"#define\s+{re.escape(phase)}"
            pattern2 = rf"{re.escape(phase)}.ticks"
            for pattern in [pattern1,pattern2]:
                if not re.search(pattern, full_file_text):
                    raise ValueError("Phase {} not found in possible defines".format(phase))
        if not isinstance(x_axis_plotting,str):
            raise ValueError("x_axis_plotting must be a string")
        if x_axis_plotting not in ["two_theta","d","Q"]:
            raise ValueError("x_axis_plotting must be 'two_theta', 'd', or 'Q'")
        if x_range_plotting is not None:
            if not isinstance(x_range_plotting,list):
                raise ValueError("x_range_plotting must be a list")
            if len(x_range_plotting) != 2:
                raise ValueError("x_range_plotting must have two elements")
            if not x_range_plotting[0] < x_range_plotting[1]:
                raise ValueError("x_range_plotting must be in ascending order")
        if set_starting_LPs is not None:
            assert isinstance(set_starting_LPs,dict), "set_starting_LPs must be a dictionary"
            for key in set_starting_LPs.keys():
                assert isinstance(key,str), "Keys of set_starting_LPs must be strings"
                assert isinstance(set_starting_LPs[key],float), "Values of set_starting_LPs must be floats - note code only works for cubic phases."
                if check_starting_LP_keys_in_phases_to_include:
                    assert key in phases_to_include, "Keys of set_starting_LPs must be in phases_to_include"
                assert set_starting_LPs[key] > 0, "Values of set_starting_LPs must be positive"       
        if background_params is not None:
            if not isinstance(background_params,list): 
                raise Exception("background_params must be None or a list")
            if not all([isinstance(param,float) or isinstance(param,int) for param in background_params]):
                raise Exception("background_params must be None or a list of numbers")
        assert len(phases_to_include) == len(set(phases_to_include)), "Error: duplicates in {}".format(phases_to_include)
        assert isinstance(refine_zero_error,bool), "refine_zero_error must be a boolean"

        # set working directory
        if working_directory is None:
            working_directory = self.working_directory
        else:
            self.working_directory = working_directory

        # run refinement
        if not use_outfile:
            sample_name = data_path.replace("/","\\").split("\\")[-1].replace(".xye","")
            filename_inp = self.run_refinement_from_template(
                "analysis",
                sample_name=sample_name,
                sample_type="SOEC",
                data_path=data_path,
                line_editing_method=self.__SOEC_line_editing_method,
                method_args={
                    "phases_to_include":phases_to_include,
                    "starting_LPs":set_starting_LPs,
                    "background_params":background_params,
                    "refine_zero_error":refine_zero_error,
                    "starting_zero_error":starting_zero_error,
                },
                working_directory=working_directory,
            )
            filename_out = filename_inp.replace(".inp",".out")
        else:
            filename_out = out_file
            sample_name = out_file.replace("/","\\").split("\\")[-1].replace(".out","")
            self.run_refinement_from_outfile(
                out_file=out_file,
                phases_to_include=phases_to_include,
                sample_name=out_file.replace(".out",""),
            )

        # read output file
        assert os.path.exists(filename_out), "Refinement failed - output file does not exist at {}".format(filename_out)
        f_out = open(filename_out,"r")
        text = f_out.read()
        f_out.close()

        # load fit_params from refinement
        rwp = float( re.findall("r_wp  [0-9.]*",text)[0].split()[1] )
        gof = float( re.findall("gof  [0-9.]*",text)[0].split()[1] )

        # load weight percent from refinement
        str_sections = text.split("#ifdef")
        weight_percents = {}
        for num,section in enumerate(str_sections):
            if num > 0: # skip before first ifdef
                if "str" in section and "hkl_Is" not in section:
                    if str_sections[num-1].strip()[-1] != "'": # if this section was included

                        weight_percent_terms = re.findall("weight_percent [ ]*[0-9.]*",section)
                        assert len(weight_percent_terms) == 1, "More than one weight percent term found in section: {}".format(section)
                        weight_percent_term = weight_percent_terms[0].strip()
                        weight_percent = float(weight_percent_term.split()[1])
                        phase_name = section.strip().split()[0]
                        weight_percents[phase_name] = weight_percent
        
        if makeplot:
            self.make_all_plots(
                out_file=filename_out,
                xyd_file="{}_analysis.xyd".format(sample_name),
                tickfiles=["{}_{}.ticks".format(sample_name,phase) for phase in phases_to_include],
                extensive_plot_outputs=extensive_plot_outputs,
                x_axis_plotting=x_axis_plotting,
            )
        
        if clear_directory_after_run:
            self.clear_working_directory()

        if return_metrics:
            return rwp, gof
    
    def __count_spinel_phases_SOEC(
        self,
        Q_full,
        intensity_full, 
        height_threshold=None, 
        prominence_threshold=None,
        plot_positions=False,
    ):
        """
        Count how many (Co,Fe)3O4 spinel [311] peaks are visible in the Q-range where
        Fe3O4, mixed Fe/Co spinel and Co3O4 peaks appear, using SciPy's find_peaks. More
        than 3 detected peaks is treated as an over-sensitive search (only 3 spinel
        end-members are considered), so the prominence threshold is relaxed and the
        search retried recursively.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            height_threshold: minimum peak height; defaults to 2.5% of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to 1% of
                                  max(intensity_full), relaxed by +0.1 and retried
                                  recursively if more than 3 peaks are found.
            plot_positions: if True, plot the cropped region with detected peak
                            positions marked.

        Returns:
            numpy.ndarray or None - Q positions of the detected peaks, or None if none
            are found.

        Raises:
            ValueError: if height_threshold or prominence_threshold is negative.
        """

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.025
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.01

        #check thresholds are reasonable
        if height_threshold < 0 or prominence_threshold < 0:
            raise ValueError(
                "height_threshold ({}) and prominence_threshold ({}) must be non-negative.".format(
                    height_threshold,
                    prominence_threshold,
                )
            )

        # crop data
        Q_min = 2.455
        Q_max = 2.565
        intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
        Q = np.array([Q_val for Q_val in Q_full if Q_min <=Q_val<=Q_max])

        # count peaks
        peaks, properties = find_peaks(
            intensity, 
            height=height_threshold,          # Peaks must be >= height_threshold
            prominence=prominence_threshold,  # Peaks must have a minimum prominence
        )

        # plot positions
        if plot_positions:
            plt.figure()
            plt.plot(Q,intensity,'.-')
            for peak in peaks:
                plt.axvline(Q[peak])
            plt.show()

        #check output
        if not len(peaks) <= 3:
            warnings.warn("More than 3 peaks in spinel region: {} peaks.".format(len(peaks)))
            return self.__count_spinel_phases_SOEC(
                Q_full,
                intensity_full, 
                height_threshold=height_threshold, 
                prominence_threshold=prominence_threshold+0.1,
                plot_positions=plot_positions,
            )
        
        #output
        if len(peaks) == 0:
            return None
        else: 
            return Q[peaks]
    
    def __check_for_LSCF(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the LSCF air-electrode phase: check for its two most
        diagnostic Bragg peaks (Q~1.585-1.65 and Q~2.235-2.303) using SciPy's
        find_peaks, without running any refinement. Used as the first-pass filter in
        automate_SOEC_analysis, ahead of a full Rietveld/Pawley test via
        __check_new_phase_improves_fit.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for LSCF by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.05
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.03

        # search
        Q_ranges_for_LSCF_rhombo_peaks = [
            [1.585,1.65],
            [2.235,2.303]
        ]
        for index,Q_range in enumerate(Q_ranges_for_LSCF_rhombo_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            local_prominence_threshold=prominence_threshold
            if index == 0: #small peak
                local_prominence_threshold = local_prominence_threshold * 0.25
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=local_prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        local_prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences'],
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tLSCF is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tLSCF is included on basis of SciPy's find_peaks function.\n")
        
        return True
    
    def __check_for_Pt(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the Pt current-collector phase: check for its characteristic
        peak at Q~2.75-2.8 using SciPy's find_peaks. See __check_for_LSCF for the
        general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for Pt Pawley phase by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.05
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.03
        
        # search
        Q_ranges_for_relevant_peaks = [
            [2.75,2.8],
        ]
        for index,Q_range in enumerate(Q_ranges_for_relevant_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            local_prominence_threshold=prominence_threshold
            if index == 1: #small peak
                local_prominence_threshold = local_prominence_threshold * 0.2
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=local_prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        local_prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences']
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tPt is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tPt is included on basis of SciPy's find_peaks function.\n")

        return True
    
    def __check_for_Ag(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the Ag current-collector phase: check for its two
        characteristic peaks (Q~2.66-2.71 and Q~3.08-3.13) using SciPy's find_peaks. See
        __check_for_LSCF for the general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for Ag Pawley phase by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.05
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.03
        
        # search
        Q_ranges_for_relevant_peaks = [
            [2.66,2.71],
            [3.08,3.13],
        ]
        for index,Q_range in enumerate(Q_ranges_for_relevant_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            local_prominence_threshold=prominence_threshold
            if index == 1: #small peak
                local_prominence_threshold = local_prominence_threshold * 0.2
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=local_prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        local_prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences']
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tAg is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tAg is included on basis of SciPy's find_peaks function.\n")

        return True
    
    def __check_for_SrO(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the SrO secondary phase: check for its two characteristic
        peaks (Q~2.09-2.16 and Q~2.42-2.49) using SciPy's find_peaks. SrO is
        near-identical to 8YSZ in symmetry and lattice parameter, so this check (and the
        Rietveld test that follows it) is only ever run where LSCF is also present. See
        __check_for_LSCF for the general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for SrO phase by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.002
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.002
        
        # search
        Q_ranges_for_relevant_peaks = [
            [2.09,2.16],
            [2.42,2.49],
        ]
        for index,Q_range in enumerate(Q_ranges_for_relevant_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            local_prominence_threshold=prominence_threshold
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=local_prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        local_prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences'],
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tSrO is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tSrO is included on basis of SciPy's find_peaks function.\n")

        return True
    
    def __check_for_YSZ(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the (cubic) 8YSZ electrolyte/fuel-electrode phase: check for
        three characteristic peaks between Q~2.08 and Q~3.49 using SciPy's find_peaks.
        See __check_for_LSCF for the general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for YSZ by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.05
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.03
        
        # search
        Q_ranges_for_relevant_peaks = [
            [2.08,2.16],
            [2.42,2.48],
            [3.41,3.49],
        ]
        for num,Q_range in enumerate(Q_ranges_for_relevant_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            local_prominence_threshold=prominence_threshold
            if num == 1: #small peak
                local_prominence_threshold = local_prominence_threshold * 0.25
            elif num == 2:
                local_prominence_threshold = local_prominence_threshold * 0.5
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=local_prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        local_prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences']
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tYSZ is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tYSZ is included on basis of SciPy's find_peaks function.\n")
        return True
    
    def __check_for_GDC(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the GDC barrier-layer phase: check for five characteristic
        peaks between Q~1.98 and Q~4.04 using SciPy's find_peaks. See __check_for_LSCF
        for the general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for GDC by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.01
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.006
        
        # search
        Q_ranges_for_relevant_peaks = [
            [1.98,2.03],
            [2.3,2.34],
            [3.25,3.3],
            [3.81,3.87],
            [3.99,4.04],
        ]
        for Q_range in Q_ranges_for_relevant_peaks:
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences']
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\tGDC is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\tGDC is included on basis of SciPy's find_peaks function.\n")

        return True
    
    def __check_for_Fe_Co_rocksalt(
            self,
            Q_full,
            intensity_full,
            f_automation_log=None,
            height_threshold=None, 
            prominence_threshold=None,
        ):
        """
        Fast pre-screen for the (Fe,Co)O rocksalt secondary phase: check for its two
        main peaks (Q~2.525-2.65 and Q~2.93-3.06) using SciPy's find_peaks; a third,
        often very small, peak near Q~4.17-4.31 is deliberately not checked here. See
        __check_for_LSCF for the general approach.

        Args:
            Q_full: full pattern's Q values.
            intensity_full: full pattern's intensities, matching Q_full.
            f_automation_log: open log file to write the peak-search results to, or
                              None.
            height_threshold: minimum peak height; defaults to a fraction of
                              max(intensity_full).
            prominence_threshold: minimum peak prominence; defaults to a fraction of
                                  max(intensity_full).

        Returns:
            bool - True if a peak was found in every characteristic Q-range for this
            phase, False otherwise.
        """

        #write to log file
        if f_automation_log is not None:
            f_automation_log.write("Checking for (Fe,Co)O rocksalt by counting peaks.\n")

        # determine height and prominence
        if height_threshold is None:
            height_threshold = max(intensity_full) * 0.01
        if prominence_threshold is None:
            prominence_threshold = max(intensity_full) * 0.003
        
        # search
        Q_ranges_for_relevant_peaks = [
            [2.525,2.65],
            [2.93,3.06],
            # [4.17,4.31], # this peak can be very small
        ]
        for num,Q_range in enumerate(Q_ranges_for_relevant_peaks):
            Q_min = Q_range[0]
            Q_max = Q_range[1]
            if f_automation_log is not None:
                f_automation_log.write("\tChecking for peaks between {} and {}.\n".format(Q_min,Q_max))
            intensity = np.array([i for i,Q in zip(intensity_full, Q_full) if Q_min <=Q<=Q_max])
            peaks, properties = find_peaks(
                intensity, 
                height=height_threshold,          # Peaks must be >= height_threshold
                prominence=prominence_threshold,  # Peaks must have a minimum prominence
            )
            if f_automation_log is not None:
                f_automation_log.write(
                    "\t\t{} peaks identified with height and prominence thresholds: {} and {}.\n\t\t\tpeak heights: {}\n\t\t\tpeak prominences: {}\n".format(
                        len(peaks),
                        height_threshold,
                        prominence_threshold,
                        properties['peak_heights'],
                        properties['prominences']
                    )
                )
            if len(peaks) == 0:
                if f_automation_log is not None:
                    f_automation_log.write("\t\t\t(Fe,Co)O rocksalt is excluded on basis of SciPy's find_peaks function.\n")
                return False

        if f_automation_log is not None:
            f_automation_log.write("\t\t\t(Fe,Co)O rocksalt is included on basis of SciPy's find_peaks function.\n")

        return True
    
    def __check_new_phase_improves_fit(
        self,
        data_path,
        working_directory,
        phases_to_include,
        test_phase,
        set_starting_LPs,
        background_params,
        threshold_gof,
        f_automation_log=None,
        min_scale_factor=None,
        min_peak_intensity=None, # peak intensity for Pawley phases, applies to all peaks
        refine_zero_error=False,
        starting_zero_error=0.0,
        return_gof_improvement=False,
    ):
        """
        Decide whether adding test_phase (a phase name, or list of phase names) to
        phases_to_include is justified: refine the pattern with and without the new
        phase(s), and accept them only if the improvement in goodness-of-fit exceeds
        threshold_gof and, where supplied, the refined scale factor or Pawley peak
        intensity also clears min_scale_factor/min_peak_intensity. This is the
        Rietveld/Pawley half of the phase-identification algorithm; the fast peak-search
        pre-screens (__check_for_LSCF and similar) are the other half.

        Args:
            data_path: path to the .xye pattern.
            working_directory: output directory for the refinements.
            phases_to_include: phases already accepted; refined both with and without
                               test_phase.
            test_phase: candidate phase name, or list of phase names, to test for
                        inclusion.
            set_starting_LPs: starting lattice parameters, passed through to the
                              "without" refinement.
            background_params: fixed background polynomial coefficients.
            threshold_gof: minimum goodness-of-fit improvement required to accept
                           test_phase.
            f_automation_log: open log file to write the decision to; required (despite
                              the None default) since later logging in this method
                              assumes it is a file object.
            min_scale_factor: minimum accepted Rietveld scale factor for test_phase
                              (non-Pawley phases only).
            min_peak_intensity: minimum accepted Pawley peak intensity for test_phase
                                (Pawley phases only), applied to every peak.
            refine_zero_error: whether to refine the zero-error term in the "without"
                               refinement.
            starting_zero_error: starting value for the zero-error term in the "without"
                                 refinement.
            return_gof_improvement: if True, return the raw goodness-of-fit improvement
                                    instead of a boolean.

        Returns:
            bool, or float if return_gof_improvement is True - whether test_phase is
            accepted, or its raw GoF improvement.

        Raises:
            AssertionError: if
                            test_phase/threshold_gof/min_scale_factor/min_peak_intensity
                            are invalid.
            Exception: if the expected scale-factor or Pawley-peak-intensity text is not
                       found in the .out file.
        """
        # check input
        if not isinstance(test_phase,str):
            assert isinstance(test_phase,list), "test_phase must be str or list of strings."
            assert all([isinstance(i,str) for i in test_phase]), "test_phase must be str or list of strings."
            test_phases = test_phase.copy()
        else:
            test_phases = [test_phase]
        assert threshold_gof >= 0, "Error: threshold_gof must be non-negative"
        if min_scale_factor is not None:
            assert isinstance(min_scale_factor,float), "Error: min_scale_factor must be a float"
            assert min_scale_factor > 0, "Error: min_scale_factor must be positive"
        if min_peak_intensity is not None:
            assert isinstance(min_peak_intensity,float), "Error: min_peak_intensity must be a float"
            assert min_peak_intensity > 0, "Error: min_peak_intensity must be positive"
            
        #write log
        if f_automation_log is not None:
            f_automation_log.write("\nChecking that the addition of new phases actually improves the fit.\n")
            f_automation_log.write("New phases are: {}.\n".format(test_phases))
            f_automation_log.write("Previous phases are: {}.\n".format(phases_to_include))
            f_automation_log.write("threshold_gof is: {}.\n".format(threshold_gof))
            if background_params is None:
                f_automation_log.write("Starting background params are not included\n")
            else: 
                f_automation_log.write("Starting background params are included\n")
            if min_scale_factor is not None:
                f_automation_log.write("min_scale_factor is: {}.\n".format(min_scale_factor))
            if min_peak_intensity is not None:
                f_automation_log.write("min_peak_intensity is: {}.\n".format(min_peak_intensity))

        # check for gof change - first runs without new phases, then takes out file and runs with them
        _, gof_without = self.run_SOEC_refinement(
            data_path=data_path,
            working_directory=working_directory,
            phases_to_include=phases_to_include,
            extensive_plot_outputs=False,
            set_starting_LPs=set_starting_LPs,
            return_metrics=True,
            clear_directory_after_run=False,
            background_params=background_params,
            use_outfile=False,
            check_starting_LP_keys_in_phases_to_include=False, # must be false for spinel testing
            refine_zero_error=refine_zero_error,
            starting_zero_error=starting_zero_error,
        )
        _, gof_with = self.run_SOEC_refinement(
            data_path=data_path,
            working_directory=working_directory,
            phases_to_include=phases_to_include + test_phases,
            extensive_plot_outputs=False,
            return_metrics=True,
            clear_directory_after_run=False,
            out_file = data_path.replace("/","\\").split("\\")[-1].replace(".xye",".out"),
            use_outfile=True,
            check_starting_LP_keys_in_phases_to_include=False, # must be false for spinel testing
        )
        gof_diff = gof_without - gof_with
        if f_automation_log is not None:
            f_automation_log.write("\tgof with new phases is: {}\n".format(gof_with))
            f_automation_log.write("\tgof without new phases is: {}\n".format(gof_without))
            f_automation_log.write("\tgof improvement is: {}\n".format(gof_diff))
            f_automation_log.write(
                "\tNew phases can be {} on the basis of GoF. Scale factor/peak height checks have not occurred at this stage.\n".format(
                    gof_diff > threshold_gof
                ).replace("True","included").replace("False","excluded")
            )
        if gof_diff < 0:
            warnings.warn(
                "gof is higher with extra phase(s) than without it, values {} > {}. New phases are {}.".format(
                    gof_with,
                    gof_without,
                    test_phases,
                )
            )

        if not gof_diff > threshold_gof:
            # if gof is not improved, return False regardless of scale factor/peak height
            self.clear_working_directory()
            return False

        if min_scale_factor is not None:
            with open(
                working_directory + "\\" + data_path.replace("/","\\").split("\\")[-1].replace(".xye",".out"),
                "r",
            ) as f:
                text = f.read()
                for test_phase in test_phases:
                    if "pawley" not in test_phase.lower():
                        scale_factor_name = test_phase + "_scale_factor"
                        if not scale_factor_name in text:
                            raise Exception(
                                "Error: scale factor name {} not found in out file.".format(scale_factor_name)
                            )
                        if text.count(scale_factor_name) < 1:
                            raise Exception(
                                "Error: {} instances of {} found".format(text.count(scale_factor_name),scale_factor_name)
                            )
                        possible_scale_factors = re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', text)
                        assert len(possible_scale_factors) == 1, "Error: {} instances of {} found".format(len(possible_scale_factors),scale_factor_name)
                        scale_factor = float(possible_scale_factors[0])
                        if not (scale_factor > min_scale_factor):
                            
                            if f_automation_log is not None:
                                f_automation_log.write(
                                    "\tScale factor for {} is {}. New phases are excluded on the basis of scale factor. Time elapsed since start of automation: {} seconds.\n\n".format(
                                        test_phase, scale_factor, (datetime.datetime.now() - self.current_automation_start_time).total_seconds()
                                    )
                                )
                            return False
                        else:
                            
                            if f_automation_log is not None:
                                f_automation_log.write(
                                    "\tScale factor for {} is {}, which exceeds the threshold {}.\n".format(
                                        test_phase, scale_factor, min_scale_factor
                                    )
                                )
        else:
            if f_automation_log is not None:
                f_automation_log.write(
                    f"\tScale factor checks for {test_phases} are not performed because no min_scale_factor supplied.\n"
                )

        if min_peak_intensity is not None:
            with open(
                working_directory + "\\" + data_path.replace("/","\\").split("\\")[-1].replace(".xye",".out"),
                "r",
            ) as f:
                text = f.read()
                for test_phase in test_phases:
                    if "pawley" in test_phase.lower():
                        possible_phase_section = [i for i in text.split("#ifdef") if i.strip().startswith(test_phase)]
                        if not len(possible_phase_section) == 1: 
                            raise Exception(
                                "Error: {} possible phases of {} found".format(len(possible_phase_section),test_phase)
                            )
                        phase_section = possible_phase_section[0]
                        lines_section = phase_section.replace("'{{{","").split("{")[1].split("}")[0].strip()
                        lines = [line for line in lines_section.split("\n") if len(line.strip()) > 0]
                        assert len(lines) == 5, "Error: lines read incorrectly. {} lines observed not 5.".format(len(lines))
                        peak_intensities = np.array([float(line.replace("=","").split()[-3].split("`_")[0]) for line in lines if '`_' in line])
                        if not all(peak_intensities > min_peak_intensity):
                            if f_automation_log is not None:
                                f_automation_log.write(
                                    "\tPeak intensity for {} is {}. New phases are excluded on the basis of peak intensity. Time elapsed since start of automation: {} seconds.\n".format(
                                        test_phase, peak_intensities, (datetime.datetime.now() - self.current_automation_start_time).total_seconds()
                                    )
                                )
                            return False
                        else:
                            if f_automation_log is not None:
                                f_automation_log.write(
                                    "\tPeak intensity for {} is {}, which exceeds the threshold for exclusion.\n".format(
                                        test_phase, peak_intensities
                                    )
                            )
        else:
            if f_automation_log is not None:
                f_automation_log.write(
                    f"\tPeak intensity checks for {test_phases} are not performed because no min_peak_intensity supplied.\n"
                )

        self.clear_working_directory()
        if f_automation_log is not None:
                f_automation_log.write(
                    "\tPhases {} are included. Time elapsed since start of automation: {} seconds.\n\n".format(
                        test_phases,
                    (datetime.datetime.now() - self.current_automation_start_time).total_seconds(),
                )
            )
        if return_gof_improvement:
            return gof_diff
        return True
    
    def automate_SOEC_analysis(
        self,
        data_path=global_data_path,
        makeplot=True,
        working_directory = None,
        x_axis_plotting="two_theta",
        x_range_plotting=None,
        f_automation_log = None,
        gof_threshold_accept_cubic_LSCF_secondary_phase = 0.05,
        gof_threshold_accept_NiO_phase = 0.05,
        gof_threshold_accept_rocksalt_phase = 0.01,
        gof_threshold_accept_rhombo_LSCF_phase = 0.12,
        gof_threshold_accept_Ag_Pawley_phase = 0.02,
        gof_threshold_accept_Pt_Pawley_phase = 0.02,
        gof_threshold_accept_GDC_phase = 0.008,
        gof_threshold_accept_SrO_phase = 0.01,
        gof_threshold_accept_Ni_YSZ_phases = 0.08,
        gof_threshold_accept_secondary_YSZ_phase = 0.16,
        gof_threshold_accept_spinel_phase = 0.001,
        GDC_Pawley_min_peak_intensity = 0.02,
        min_scale_factor_spinel=5e-10,
        allow_cubic_LSCF_secondary_phase=False,
        allow_LSCF=True,
        allow_Ni_YSZ=True,
        allow_Ag_pawley=True,
        allow_Pt_pawley=False,
        allow_GDC=True,
        allow_tetragonal_YSZ=False,
        GDC_rietveld_or_pawley="rietveld",
        primary_LSCF_phase="rhombo_LSCF",
        refine_zero_error=False,
        starting_zero_error=0.0,
    ):
        """
        Fully-automated phase identification and refinement of a single diffraction
        pattern from an SOEC cross-section, with no prior knowledge of which layer (air
        electrode, electrolyte, fuel electrode, etc.) the pattern was measured at.

        For each candidate phase, a fast peak-search pre-screen (__check_for_LSCF and
        similar) and/or a Rietveld/Pawley goodness-of-fit test
        (__check_new_phase_improves_fit) decide whether it belongs in phases_to_include;
        where both cubic and tetragonal YSZ are permitted, both are tested and the
        better-fitting one is kept as the primary YSZ phase, with the other re-tested as
        a possible secondary phase. Once the phase list is settled, a final refinement
        is run via run_SOEC_refinement. If that refinement suggests a phase was wrongly
        included (e.g. an implausibly small LSCF scale factor, or a GDC Pawley peak
        intensity too small to trust), the whole process restarts recursively with that
        phase excluded or a stricter threshold applied. f_automation_log accumulates a
        written log of every decision, including across restarts.

        Args:
            data_path: path to the .xye pattern to analyse.
            makeplot: whether to plot the final refinement.
            working_directory: output directory; defaults to self.working_directory.
            x_axis_plotting: x-axis quantity for plotting.
            x_range_plotting: x-axis range for plotting.
            f_automation_log: open log file to append to; if None, a new one is created
                              in working_directory.
            gof_threshold_accept_cubic_LSCF_secondary_phase: GoF-improvement threshold
                                                             to accept a secondary cubic
                                                             LSCF phase.
            gof_threshold_accept_NiO_phase: GoF-improvement threshold to accept NiO.
            gof_threshold_accept_rocksalt_phase: GoF-improvement threshold to accept the
                                                 (Fe,Co)O rocksalt phase.
            gof_threshold_accept_rhombo_LSCF_phase: GoF-improvement threshold to accept
                                                    rhombohedral LSCF when re-tested on
                                                    fit quality.
            gof_threshold_accept_Ag_Pawley_phase: GoF-improvement threshold to accept
                                                  the Ag Pawley phase.
            gof_threshold_accept_Pt_Pawley_phase: GoF-improvement threshold to accept
                                                  the Pt Pawley phase.
            gof_threshold_accept_GDC_phase: GoF-improvement threshold to accept GDC when
                                            re-tested on fit quality.
            gof_threshold_accept_SrO_phase: GoF-improvement threshold to accept SrO.
            gof_threshold_accept_Ni_YSZ_phases: GoF-improvement threshold to accept Ni +
                                                cubic YSZ together.
            gof_threshold_accept_secondary_YSZ_phase: GoF-improvement threshold to
                                                      accept a secondary YSZ phase
                                                      alongside the primary one.
            gof_threshold_accept_spinel_phase: GoF-improvement threshold to accept a
                                               spinel phase.
            GDC_Pawley_min_peak_intensity: minimum Pawley peak intensity required to
                                           accept the GDC Pawley phase.
            min_scale_factor_spinel: minimum Rietveld scale factor required to accept a
                                     spinel phase.
            allow_cubic_LSCF_secondary_phase: whether cubic LSCF may be tested as a
                                              secondary phase alongside rhombohedral
                                              LSCF.
            allow_LSCF: whether LSCF is considered at all.
            allow_Ni_YSZ: whether Ni/YSZ fuel-electrode phases are considered at all.
            allow_Ag_pawley: whether the Ag Pawley current-collector phase is
                             considered.
            allow_Pt_pawley: whether the Pt Pawley current-collector phase is
                             considered.
            allow_GDC: whether GDC is considered at all.
            allow_tetragonal_YSZ: whether tetragonal YSZ is tested alongside cubic YSZ
                                  (requires allow_Ni_YSZ).
            GDC_rietveld_or_pawley: "rietveld" or "pawley" - which structural model to
                                    use for GDC.
            primary_LSCF_phase: "rhombo_LSCF" or "cubic_LSCF" - which structural model
                                to use as the primary LSCF phase.
            refine_zero_error: whether to refine the zero-error term in the final
                               refinement.
            starting_zero_error: starting value for the zero-error term.

        Returns:
            None (writes the final refinement, plots, and automation log to
            working_directory as a side effect).

        Raises:
            ValueError: if any argument is an invalid type/value/combination (see checks
                        at the top of the method).
        """
        # check inputs
        if not isinstance(refine_zero_error,bool):
            raise ValueError("refine_zero_error must be a boolean")
        if not isinstance(primary_LSCF_phase,str):
            raise ValueError("primary_LSCF_phase must be a string")
        if primary_LSCF_phase not in ["rhombo_LSCF","cubic_LSCF"]:
            raise ValueError("primary_LSCF_phase must be 'rhombo_LSCF' or 'cubic_LSCF'")
        if allow_cubic_LSCF_secondary_phase and primary_LSCF_phase == "cubic_LSCF":
            raise ValueError("Cannot have cubic_LSCF as primary and secondary phase")
        if not isinstance(GDC_rietveld_or_pawley,str):
            raise ValueError("GDC_rietveld_or_pawley must be a string")
        if not GDC_rietveld_or_pawley.lower() in ["rietveld","pawley"]:
            raise ValueError("GDC_rietveld_or_pawley must be 'rietveld' or 'pawley'")
        if not isinstance(makeplot,bool):
            raise ValueError("Makeplot must be a boolean")
        if not isinstance(data_path,str):
            raise ValueError("Please provide a path to the data file")
        if not os.path.exists(data_path):
            raise ValueError("Data file at {} does not exist".format(data_path))
        if data_path[-4:] != ".xye":
            raise ValueError("Data file must be a .xye file")
        if working_directory is not None:
            if not isinstance(working_directory,str):
                raise ValueError("Working directory must be a string")
            if not os.path.exists(working_directory):
                os.mkdir(working_directory)
        if not isinstance(x_axis_plotting,str):
            raise ValueError("x_axis_plotting must be a string")
        if x_axis_plotting not in ["two_theta","d","Q"]:
            raise ValueError("x_axis_plotting must be 'two_theta', 'd', or 'Q'")
        if x_range_plotting is not None:
            if not isinstance(x_range_plotting,list):
                raise ValueError("x_range_plotting must be a list")
            if len(x_range_plotting) != 2:
                raise ValueError("x_range_plotting must have two elements")
            if not x_range_plotting[0] < x_range_plotting[1]:
                raise ValueError("x_range_plotting must be in ascending order")
        if not isinstance(gof_threshold_accept_cubic_LSCF_secondary_phase,float):
            raise ValueError("gof_threshold_accept_cubic_LSCF_secondary_phase must be a float")
        if not isinstance(gof_threshold_accept_NiO_phase,float):
            raise ValueError("gof_threshold_accept_NiO_phase must be a float")
        if not isinstance(gof_threshold_accept_rocksalt_phase,float):
            raise ValueError("gof_threshold_accept_rocksalt_phase must be a float")
        if not isinstance(gof_threshold_accept_rhombo_LSCF_phase,float):
            raise ValueError("gof_threshold_accept_rhombo_LSCF_phase must be a float")
        if not isinstance(gof_threshold_accept_Ag_Pawley_phase,float):
            raise ValueError("gof_threshold_accept_Ag_Pawley_phase must be a float")
        if not isinstance(gof_threshold_accept_Pt_Pawley_phase,float):
            raise ValueError("gof_threshold_accept_Pt_Pawley_phase must be a float")
        if not isinstance(gof_threshold_accept_GDC_phase,float):
            raise ValueError("gof_threshold_accept_GDC_phase must be a float")
        if not isinstance(gof_threshold_accept_SrO_phase,float):
            raise ValueError("gof_threshold_accept_SrO_phase must be a float")
        if not isinstance(gof_threshold_accept_Ni_YSZ_phases,float):
            raise ValueError("gof_threshold_accept_Ni_YSZ_phases must be a float")
        if not isinstance(gof_threshold_accept_secondary_YSZ_phase,float):
            raise ValueError("gof_threshold_accept_secondary_YSZ_phase must be a float")
        if not isinstance(gof_threshold_accept_spinel_phase,float):
            raise ValueError("gof_threshold_accept_spinel_phase must be a float")
        if not isinstance(GDC_Pawley_min_peak_intensity,float):
            raise ValueError("GDC_Pawley_min_peak_intensity must be a float")
        if not isinstance(min_scale_factor_spinel,float):
            raise ValueError("min_scale_factor_spinel must be a float")
        if not isinstance(allow_cubic_LSCF_secondary_phase,bool):
            raise ValueError("allow_cubic_LSCF_secondary_phase must be a boolean")
        if not isinstance(allow_Ni_YSZ,bool):
            raise ValueError("allow_Ni_YSZ must be a boolean")
        if not isinstance(allow_LSCF,bool):
            raise ValueError("allow_LSCF must be a boolean")
        if not isinstance(allow_Ag_pawley,bool):
            raise ValueError("allow_Ag_pawley must be a boolean")
        if not isinstance(allow_Pt_pawley,bool):
            raise ValueError("allow_Pt_pawley must be a boolean")
        if not isinstance(allow_GDC,bool):
            raise ValueError("allow_GDC must be a boolean")
        if not isinstance(allow_tetragonal_YSZ,bool):
            raise ValueError("allow_tetragonal_YSZ must be a boolean")

        # set working directory
        if working_directory is None:
            working_directory = self.working_directory
        else:
            self.working_directory = working_directory
        
        # generate automation log
        if f_automation_log is None:
            self.current_automation_start_time = datetime.datetime.now()
            log_prefix = (
                data_path.replace("/","\\").split("\\")[-1].replace(".dat","").replace(".xye","").replace("_000_C","")
            )
            f_automation_log = open(f"{working_directory}/{log_prefix}_automation_log.log","w")
            f_automation_log.write("Beginning automation log for {}.\n".format(data_path.replace("/","\\").split("\\")[-1]))
            f_automation_log.write(
                "Beginning automated analysis on {} UTC ({} local time)\n".format(
                    datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )
            )
            f_automation_log.write(
                "Using an AnalysisEngine initiated at {} \n".format(
                    self.engine_initiation_time.strftime("%Y-%m-%d %H:%M:%S"),
                )
            )
        else:
            f_automation_log.write("\n\nResetting algorithm, writing to pre-existing automation log.\n\n")

        # get raw data in d-spacing
        data = np.loadtxt(data_path,skiprows=self.xye_datafile_skiprows)
        two_theta = data[:,0]
        y_exp = data[:,1]
        d = 0.5 * self.wavelength / np.sin(two_theta * np.pi / 360)
        Q = 4 * np.pi * np.sin(two_theta * np.pi / 360) / self.wavelength

        # determine GDC phase
        GDC_phase_name = "GDC_" + GDC_rietveld_or_pawley.replace("p","P").replace("rietveld","phase")

        # initialise phases_to_include
        phases_to_include = []

        # check for primary LSCF phase (secondary is cubic, if primary is rhombo)
        if allow_LSCF:
            if self.__check_for_LSCF(Q,y_exp,f_automation_log):
                phases_to_include.append(primary_LSCF_phase)
                # note: if LSCF not added here, we check again later on the basis of gof
        
        # run a simple refinement to obtain background parameters
        bkg_test_phases = phases_to_include.copy()
        if len(bkg_test_phases) == 0:
            bkg_test_phases.append("cubic_YSZ_phase")
        background_params = self.__get_background_params(
            data_path=data_path,
            working_directory=working_directory,
            phases_to_include=bkg_test_phases,
            f_automation_log=f_automation_log,
            background_params=None,
            starting_LPs=None,
            refine_zero_error=refine_zero_error,
            starting_zero_error=starting_zero_error,
        )

        # determine if GDC is needed
        if allow_GDC and self.__check_for_GDC(Q,y_exp,f_automation_log=f_automation_log):
            phases_to_include.append(GDC_phase_name) # GDC_phase or GDC_Pawley
            # note: if GDC not added here, we check again later on the basis of gof

        # check for YSZ phase
        if allow_Ni_YSZ:

            # if peaks are present, include the phases. Only do this if no tetragonal YSZ allowed, otherwise we need to check properly
            if not allow_tetragonal_YSZ and (self.__check_for_YSZ(Q,y_exp,f_automation_log=f_automation_log,)):
                phases_to_include.append("cubic_YSZ_phase")
                phases_to_include.append("Ni_phase")               

            # do advanced check if LSCF not present or tetragonal YSZ allowed
            elif allow_tetragonal_YSZ or (primary_LSCF_phase not in phases_to_include): 
                
                local_phases_to_include = phases_to_include.copy()
                if len(local_phases_to_include) == 0:
                    local_phases_to_include.append(GDC_phase_name)

                if not allow_tetragonal_YSZ:
                    if self.__check_new_phase_improves_fit(
                        data_path=data_path,
                        working_directory=working_directory,
                        phases_to_include=local_phases_to_include,
                        test_phase=["Ni_phase","cubic_YSZ_phase"],
                        set_starting_LPs=None,
                        background_params=background_params,
                        threshold_gof=gof_threshold_accept_Ni_YSZ_phases,
                        f_automation_log=f_automation_log,
                        min_scale_factor=2e-6,
                        refine_zero_error=refine_zero_error,
                        starting_zero_error=starting_zero_error,
                    ):
                        phases_to_include.append("cubic_YSZ_phase")
                        phases_to_include.append("Ni_phase")
                else:
                    f_automation_log.write("\nChecking for cubic and tetragonal YSZ phases separately as both allowed.\n")
                    cubic_YSZ_gof = self.__check_new_phase_improves_fit(
                        data_path=data_path,
                        working_directory=working_directory,
                        phases_to_include=local_phases_to_include,
                        test_phase=["Ni_phase","cubic_YSZ_phase"],
                        set_starting_LPs=None,
                        background_params=background_params,
                        threshold_gof=gof_threshold_accept_Ni_YSZ_phases,
                        f_automation_log=f_automation_log,
                        min_scale_factor=2e-6,
                        refine_zero_error=refine_zero_error,
                        starting_zero_error=starting_zero_error,
                        return_gof_improvement=True,
                    )
                    tetragonal_YSZ_gof = self.__check_new_phase_improves_fit(
                        data_path=data_path,
                        working_directory=working_directory,
                        phases_to_include=local_phases_to_include,
                        test_phase=["Ni_phase","tetragonal_YSZ_phase"],
                        set_starting_LPs=None,
                        background_params=background_params,
                        threshold_gof=gof_threshold_accept_Ni_YSZ_phases,
                        f_automation_log=f_automation_log,
                        min_scale_factor=2e-6,
                        refine_zero_error=refine_zero_error,
                        starting_zero_error=starting_zero_error,
                        return_gof_improvement=True,
                    )

                    if not (
                        isinstance(cubic_YSZ_gof,bool) and not cubic_YSZ_gof and isinstance(tetragonal_YSZ_gof,bool) and not tetragonal_YSZ_gof
                    ): # i.e. there is no YSZ phases
                        primary_YSZ_phase = None

                        threshold_tetragonal_YSZ_improvement = 0.1

                        if isinstance(cubic_YSZ_gof,bool) and not cubic_YSZ_gof:
                            primary_YSZ_phase = "tetragonal_YSZ_phase"
                            f_automation_log.write("\tTetragonal YSZ phase selected as primary YSZ phase as no cubic YSZ phase was accepted.\n")
                        elif isinstance(tetragonal_YSZ_gof,bool) and not tetragonal_YSZ_gof:
                            primary_YSZ_phase = "cubic_YSZ_phase"
                            f_automation_log.write("\tCubic YSZ phase selected as primary YSZ phase as no tetragonal YSZ phase was accepted.\n")
                        elif cubic_YSZ_gof + threshold_tetragonal_YSZ_improvement >= tetragonal_YSZ_gof:
                            primary_YSZ_phase =  "cubic_YSZ_phase"
                            f_automation_log.write("\tCubic YSZ phase selected as primary YSZ phase as it had higher gof improvement ({} vs {}).\n".format(cubic_YSZ_gof,tetragonal_YSZ_gof))
                        elif tetragonal_YSZ_gof > cubic_YSZ_gof + threshold_tetragonal_YSZ_improvement:
                            primary_YSZ_phase =  "tetragonal_YSZ_phase"
                            f_automation_log.write("\tTetragonal YSZ phase selected as primary YSZ phase as it had higher gof improvement ({} vs {}).\n".format(tetragonal_YSZ_gof,cubic_YSZ_gof))
                        else:
                            raise Exception("Error in YSZ phase selection logic.")
                        
                        phases_to_include.append(primary_YSZ_phase)
                        phases_to_include.append("Ni_phase")

                        if not (
                            (isinstance(cubic_YSZ_gof,bool) and not cubic_YSZ_gof) or (isinstance(tetragonal_YSZ_gof,bool) and not tetragonal_YSZ_gof)
                        ):
                            f_automation_log.write("\nChecking for secondary YSZ phase now that primary YSZ phase determined to be {}.\n".format(primary_YSZ_phase))

                            potential_secondary_YSZ_phase = "tetragonal_YSZ_phase" if primary_YSZ_phase == "cubic_YSZ_phase" else "cubic_YSZ_phase"
                            if self.__check_new_phase_improves_fit(
                                data_path=data_path,
                                working_directory=working_directory,
                                phases_to_include=phases_to_include,
                                test_phase=[ potential_secondary_YSZ_phase],
                                set_starting_LPs=None,
                                background_params=background_params,
                                threshold_gof=gof_threshold_accept_secondary_YSZ_phase,
                                f_automation_log=f_automation_log,
                                min_scale_factor=2e-6,
                                refine_zero_error=refine_zero_error,
                                starting_zero_error=starting_zero_error,
                            ):
                                phases_to_include.append(potential_secondary_YSZ_phase)

        # check for NiO phase if Ni is present
        if allow_Ni_YSZ and "Ni_phase" in phases_to_include:

            # check for NiO phase
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="NiO_phase",
                set_starting_LPs=None,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_NiO_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=2e-6,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("NiO_phase")
        
        # obtain fresh background params
        background_params = self.__get_background_params(
            data_path=data_path,
            working_directory=working_directory,
            phases_to_include=bkg_test_phases,
            f_automation_log=f_automation_log,
            background_params=background_params,
            starting_LPs=None,
            refine_zero_error=refine_zero_error,
            starting_zero_error=starting_zero_error,
        )
        
        # check again for GDC using gof - remove if not present
        if allow_GDC:
            local_phases_to_include = [i for i in phases_to_include if i != GDC_phase_name]
            if len(local_phases_to_include) == 0: # note sometimes we get error as phases_to_include can be empty at this point
                local_phases_to_include.append(primary_LSCF_phase)
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=local_phases_to_include,
                test_phase=GDC_phase_name,
                set_starting_LPs=None,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_GDC_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=2e-10,
                min_peak_intensity=GDC_Pawley_min_peak_intensity,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                if GDC_phase_name not in phases_to_include:
                    phases_to_include.append(GDC_phase_name)
            else:
                phases_to_include = [i for i in phases_to_include if i != GDC_phase_name]
        
        # check again for LSCF using gof
        if allow_LSCF and primary_LSCF_phase not in phases_to_include:
            local_phases_to_include = phases_to_include.copy()
            if len(local_phases_to_include) == 0:
                local_phases_to_include.append(GDC_phase_name)
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=local_phases_to_include,
                test_phase=primary_LSCF_phase,
                set_starting_LPs=None,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_rhombo_LSCF_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=2e-7,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append(primary_LSCF_phase)
            
        # determine if (Fe1-xCox)O rocksalt is needed (only if LSCF is present)
        if primary_LSCF_phase in phases_to_include:
            if not self.__check_for_Fe_Co_rocksalt(Q,y_exp,f_automation_log=f_automation_log,):
                # given this approach is glitchy due to background, 
                # we should still allow rocksalt phase, but make it harder
                actual_gof_threshold_accept_rocksalt_phase = gof_threshold_accept_rocksalt_phase * 2.5
            else: 
                actual_gof_threshold_accept_rocksalt_phase = gof_threshold_accept_rocksalt_phase
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="Co_Fe_rocksalt",
                set_starting_LPs=None,
                background_params=background_params,
                threshold_gof=actual_gof_threshold_accept_rocksalt_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=None,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("Co_Fe_rocksalt")
            
        # determine if SrO is needed (only if LSCF is present)
        if primary_LSCF_phase in phases_to_include:
            if not self.__check_for_SrO(Q,y_exp,f_automation_log=f_automation_log,):
                # given this approach is glitchy due to background, 
                # we should still allow SrO phase, but make it harder
                actual_gof_threshold_accept_SrO_phase = gof_threshold_accept_SrO_phase * 5
            else:
                actual_gof_threshold_accept_SrO_phase = gof_threshold_accept_SrO_phase

            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="SrO_phase",
                set_starting_LPs=None,
                background_params=background_params,
                threshold_gof=actual_gof_threshold_accept_SrO_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=2e-7,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("SrO_phase")

        # count spinel phases
        if primary_LSCF_phase in phases_to_include:
            f_automation_log.write("\nChecking for spinel phases.\n")
            spinel_peak_centers_Q = self.__count_spinel_phases_SOEC(Q,y_exp)
            possible_spinel_phases = []
            if not spinel_peak_centers_Q is None: #i.e. if there are spinel peaks
                spinel_LPs = np.sort( 
                    2*np.pi * np.sqrt(11) / np.array(spinel_peak_centers_Q) # convert Q for [311] peaks to cubic lattice parameter
                )
                f_automation_log.write("\t{} spinel phases detected.\n".format(len(spinel_LPs)))
                if len(spinel_LPs) == 3:
                    possible_spinel_phases = possible_spinel_phases + ["Fe3O4_phase","CoFe3O4_phase","Co3O4_phase"]
                    starting_LPs = {
                        "Fe3O4_phase":spinel_LPs[2],
                        "CoFe3O4_phase":spinel_LPs[1],
                        "Co3O4_phase":spinel_LPs[0],
                    }
                elif len(spinel_LPs) == 2:
                    possible_spinel_phases = possible_spinel_phases + ["Fe3O4_phase","Co3O4_phase"]
                    starting_LPs = {
                        "Fe3O4_phase":spinel_LPs[1],
                        "Co3O4_phase":spinel_LPs[0],
                    }
                elif len(spinel_LPs) == 1:
                    if spinel_LPs[0] > 8.24:
                        spinel_name = "Fe3O4_phase"
                    else:
                        spinel_name = "Co3O4_phase"
                    possible_spinel_phases = possible_spinel_phases + [spinel_name]
                    starting_LPs = {
                        spinel_name:spinel_LPs[0],
                    }
                else:
                    raise Exception("Unexpected number of spinel peaks found.")
            else:
                starting_LPs = None
                f_automation_log.write("\tNo spinel phases detected.\n")
        else:
            starting_LPs = None
            f_automation_log.write("\nNot checking for spinel phases due to absence of LSCF.\n")

        # check spinel phases actually improve fit
        if primary_LSCF_phase in phases_to_include and len(possible_spinel_phases) > 0:
            for possible_spinel_phase in possible_spinel_phases:
                if self.__check_new_phase_improves_fit(
                    data_path=data_path,
                    working_directory=working_directory,
                    phases_to_include=phases_to_include,
                    test_phase=possible_spinel_phase,
                    set_starting_LPs={
                        key: starting_LPs[key] for key in starting_LPs.keys() 
                        if key in (phases_to_include + [possible_spinel_phase])
                    },
                    background_params=None,
                    threshold_gof=gof_threshold_accept_spinel_phase,
                    f_automation_log=f_automation_log,
                    min_scale_factor=min_scale_factor_spinel,
                    refine_zero_error=refine_zero_error,
                    starting_zero_error=starting_zero_error,
                ):
                    phases_to_include.append(possible_spinel_phase)
                else:
                    del starting_LPs[possible_spinel_phase]

        # check for cubic LSCF phase
        if allow_cubic_LSCF_secondary_phase and "rhombo_LSCF" in phases_to_include:
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="cubic_LSCF",
                set_starting_LPs=starting_LPs,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_cubic_LSCF_secondary_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=None,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("cubic_LSCF")

        # if Ag is present, refine with the Ag Pawley phase too
        #  Note Rietveld doesn't work with this current collector material
        if allow_Ag_pawley and self.__check_for_Ag(Q,y_exp,f_automation_log=f_automation_log):
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="Ag_Pawley",
                set_starting_LPs=starting_LPs,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_Ag_Pawley_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=None,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("Ag_Pawley")

        # if Pt is present, refine with the Pt Pawley phase too
        #  Note Rietveld doesn't work with this current collector material
        if allow_Pt_pawley and self.__check_for_Pt(Q,y_exp,f_automation_log=f_automation_log):
            if self.__check_new_phase_improves_fit(
                data_path=data_path,
                working_directory=working_directory,
                phases_to_include=phases_to_include,
                test_phase="Pt_Pawley",
                set_starting_LPs=starting_LPs,
                background_params=background_params,
                threshold_gof=gof_threshold_accept_Pt_Pawley_phase,
                f_automation_log=f_automation_log,
                min_scale_factor=None,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            ):
                phases_to_include.append("Pt_Pawley")

        # run actual refinement
        f_automation_log.write(
            "\nNow preparing to run actual refinement with the following phases: {}".format(phases_to_include)
        )
        rwp, gof = self.run_SOEC_refinement(
            data_path=data_path,
            working_directory=working_directory,
            phases_to_include=phases_to_include,
            x_axis_plotting="Q",
            extensive_plot_outputs=True,
            set_starting_LPs=starting_LPs,
            return_metrics=True,
            clear_directory_after_run=False,
            background_params=background_params,
            refine_zero_error=refine_zero_error,
            starting_zero_error=starting_zero_error,
        )

        if rwp > 10:
            warnings.warn("Warning: rwp is high, at {}. Gof is {}.".format(rwp,gof))
        
        # do we recursively continue or stop here - need to check out file
        out_filenames = [i for i in os.listdir(working_directory) if i.endswith(".out")]
        if not len(out_filenames) == 1:
            raise Exception(
                "{} files found in working directory {}".format(len(out_filenames),working_directory)
            )
        out_filename = working_directory + "/" + out_filenames[0]
        rerun_recursively = False
        if (
            allow_LSCF and allow_Ni_YSZ and 
            primary_LSCF_phase in phases_to_include and "cubic_YSZ_phase" in phases_to_include
        ):
            # this is because sometimes we get very small LSCF phases which are clearly not present
            # being assigned in the YSZ region
            with open(out_filename, "r") as f:
                text = f.read() 
                split_text = text.split("#ifdef")
                rhombo_LSCF_phase = [i for i in split_text if i.strip().startswith(primary_LSCF_phase)][0]
            possible_LSCF_SF = re.findall(
                'scale\s{}_scale_factor\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'.format(primary_LSCF_phase), 
                rhombo_LSCF_phase
            )
            assert len(possible_LSCF_SF) == 1
            LSCF_SF = float(
                possible_LSCF_SF[0]
            )
            LSCF_threshold_recursion=2e-7
            if LSCF_SF < LSCF_threshold_recursion: 
                f_automation_log.write(
                    "\nMust restart the automation with LSCF forbidden because LSCF scale factor is {} and threshold is {}.\n".format(
                        LSCF_SF,LSCF_threshold_recursion
                    )
                )
                rerun_recursively = True
                allow_cubic_LSCF_secondary_phase=False
                allow_LSCF=False
        elif (
            len(phases_to_include) == 1 and GDC_phase_name in phases_to_include
            and allow_LSCF and gof_threshold_accept_rhombo_LSCF_phase > 0.02
        ):  
            # if there is only one assigned phase, there's a good chance LSCF is present but the peaks are very small
            # this is true of LSCF because the air electrode is quite crumbly and susceptible to having very little scattering
            f_automation_log.write("\nMust restart the automation with reduced LSCF threshold.")
            new_rhombo_LSCF_gof_threshold = max(gof_threshold_accept_rhombo_LSCF_phase - 0.04,0.01)
            f_automation_log.write(
                "\n\tIt was {} and now it is {}\n".format(
                    gof_threshold_accept_rhombo_LSCF_phase,
                    new_rhombo_LSCF_gof_threshold,
                )
            )
            rerun_recursively = True
            gof_threshold_accept_rhombo_LSCF_phase = new_rhombo_LSCF_gof_threshold
        if GDC_phase_name in phases_to_include and "pawley" in GDC_phase_name.lower(): # check if the peak intensities are above a certain threshold
            peak_names = [
                "GDC_Pawley_first_peak_intensity","GDC_Pawley_second_peak_intensity",
                "GDC_Pawley_third_peak_intensity","GDC_Pawley_fourth_peak_intensity",
                "GDC_Pawley_fifth_peak_intensity",
            ]
            f_out = open(out_filename,"r")
            text = f_out.read()
            f_out.close()
            for peak_name in peak_names:
                possible_peak_intensity = re.findall(
                    '{}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)`_'.format(peak_name), 
                    text
                )
                assert len(possible_peak_intensity) == 1, "There are {} possible {} lines.".format(
                    len(possible_peak_intensity),
                    peak_name,
                )
                I = float(possible_peak_intensity[0])
                
                # this is very similar to the test when we decide whether to include/exclude GDC so we can probably go easy, hence divide by factor
                if I < GDC_Pawley_min_peak_intensity / 10 : 
                    allow_GDC = False
                    rerun_recursively = True
                    f_automation_log.write(
                        "\nMust restart the automation with GDC_pawley phase excluded due to {} peak intensity {}.".format(peak_name,I)
                    )
                    break

        # do we rerun recursively
        if rerun_recursively:
            f_automation_log.write("\nAutomation restarting now!\n")
            self.clear_working_directory(include_directory=False,include_log_file=False)
            self.automate_SOEC_analysis(
                data_path=data_path,
                makeplot=makeplot,
                working_directory = working_directory,
                x_axis_plotting=x_axis_plotting,
                x_range_plotting=x_range_plotting,
                f_automation_log = f_automation_log,
                gof_threshold_accept_cubic_LSCF_secondary_phase = gof_threshold_accept_cubic_LSCF_secondary_phase,
                gof_threshold_accept_NiO_phase = gof_threshold_accept_NiO_phase,
                gof_threshold_accept_rocksalt_phase = gof_threshold_accept_rocksalt_phase,
                gof_threshold_accept_rhombo_LSCF_phase = gof_threshold_accept_rhombo_LSCF_phase,
                gof_threshold_accept_Ag_Pawley_phase = gof_threshold_accept_Ag_Pawley_phase,
                gof_threshold_accept_Pt_Pawley_phase = gof_threshold_accept_Pt_Pawley_phase, 
                gof_threshold_accept_secondary_YSZ_phase=gof_threshold_accept_secondary_YSZ_phase,               
                gof_threshold_accept_spinel_phase = gof_threshold_accept_spinel_phase,
                gof_threshold_accept_GDC_phase = gof_threshold_accept_GDC_phase,
                gof_threshold_accept_SrO_phase = gof_threshold_accept_SrO_phase,
                allow_cubic_LSCF_secondary_phase=allow_cubic_LSCF_secondary_phase,
                min_scale_factor_spinel=min_scale_factor_spinel,
                allow_LSCF=allow_LSCF,
                allow_Ni_YSZ=allow_Ni_YSZ,
                allow_Ag_pawley=allow_Ag_pawley,
                allow_Pt_pawley=allow_Pt_pawley,
                allow_GDC=allow_GDC,
                allow_tetragonal_YSZ=allow_tetragonal_YSZ,
                GDC_rietveld_or_pawley=GDC_rietveld_or_pawley,
                primary_LSCF_phase=primary_LSCF_phase,
                refine_zero_error=refine_zero_error,
                starting_zero_error=starting_zero_error,
            )
        else:
            f_automation_log.write("\nAutomation complete.\n")
            f_automation_log.write("\nPhases included are: {}.\n".format(phases_to_include))
            f_automation_log.write(
                "Time elapsed since start of automation: {} seconds.\n".format(
                    (datetime.datetime.now() - self.current_automation_start_time).total_seconds()
                )
            )
            f_automation_log.write(
                "Time elapsed since AnalysisEngine initialization: {} seconds.\n".format(
                    (datetime.datetime.now() - self.engine_initiation_time).total_seconds()
                )
            )
            f_automation_log.close()

    def make_all_plots(
        self,
        out_file,
        xyd_file,
        tickfiles,  
        x_axis_plotting="Q",    
        extensive_plot_outputs=True,
    ):
        """
        Parse a completed refinement's .out file for Rwp, goodness-of-fit and per-phase
        weight percent, then plot the fit via __plot_fit: once over the full pattern,
        and again (if extensive_plot_outputs) over several fixed Q windows chosen to
        show particular phases/peaks more clearly - only implemented for
        x_axis_plotting="Q".

        Args:
            out_file: path to the completed refinement's .out file.
            xyd_file: .xyd file (observed/calculated/difference columns) to plot.
            tickfiles: .ticks files, one per included phase.
            x_axis_plotting: x-axis quantity for plotting; extensive_plot_outputs is
                             only implemented for "Q".
            extensive_plot_outputs: if True, also plot several fixed Q windows chosen to
                                    show particular phases/peaks.

        Returns:
            None.

        Raises:
            Exception: if extensive_plot_outputs is True with x_axis_plotting other than
                       "Q".
        """
        f_out = open(out_file,"r")
        text = f_out.read()
        f_out.close()

        # load fit_params from refinement
        rwp = float( re.findall("r_wp  [0-9.]*",text)[0].split()[1] )
        gof = float( re.findall("gof  [0-9.]*",text)[0].split()[1] )

        # load weight percent from refinement
        str_sections = text.split("#ifdef")
        weight_percents = {}
        for num,section in enumerate(str_sections):
            if num > 0: # skip before first ifdef
                if "str" in section and "hkl_Is" not in section:
                    if str_sections[num-1].strip()[-1] != "'": # if this section was included

                        weight_percent_terms = re.findall("weight_percent [ ]*[0-9.]*",section)
                        assert len(weight_percent_terms) == 1, "More than one weight percent term found in section: {}".format(section)
                        weight_percent_term = weight_percent_terms[0].strip()
                        weight_percent = float(weight_percent_term.split()[1])
                        phase_name = section.strip().split()[0]
                        weight_percents[phase_name] = weight_percent

        self.__plot_fit(
            xyd_file,
            tickfiles,
            rwp=rwp,
            gof=gof,
            x_axis=x_axis_plotting,
            x_range=None,
            weight_percent_dict=weight_percents,
        )
        if extensive_plot_outputs:
            if x_axis_plotting == "Q":
                ranges = [
                    [2.2,2.4],
                    [3.15,3.45], # GDC peak
                    [3.8,4.2],
                    [2.3,2.75], # check spinel peaks
                    [2,8],
                ]
                for current_range in ranges:
                    self.__plot_fit(
                        xyd_file,
                        tickfiles,
                        rwp=rwp,
                        gof=gof,
                        x_axis=x_axis_plotting,
                        x_range=current_range,
                        file_output_name_ending="_{}-{}".format(
                            current_range[0],
                            current_range[1]
                        ).replace(".","p"),
                        weight_percent_dict=weight_percents,
                    )
            else:
                raise Exception("Extensive plot outputs only implemented for Q axis plotting")

    def run_SOEC_analysis(
        self,
        x_axis_plotting="Q",
        rerun_refinements = False,
        remake_plots = True,
        SOEC_data_folder = "SOEC4",
        make_heatmaps_rowcol = False,
        make_heatmaps_pos = True,
        make_histograms = True,
        make_correlation_plots = True,
        current_collector_phase = "Ag_phase",
        allow_fuel_electrode_phases = True,
        allow_cubic_LSCF_secondary_phase = False,
        allow_tetragonal_YSZ = False,
        GDC_rietveld_or_pawley = "pawley",
        primary_LSCF_phase = "cubic_LSCF",
        refine_zero_error=False,
        starting_zero_error=0.0,
    ):
        """
        Top-level entry point: run (or reuse) the automated phase-identification and
        refinement protocol (automate_SOEC_analysis) over every diffraction pattern in a
        2D scan of an SOEC fragment (SOEC_data_folder, e.g. "2024-12_SOEC4"), then
        collect the per-pixel results - lattice parameters, phase presence, scale
        factors, goodness-of-fit, etc. - into 2D arrays and generate diagnostic
        heatmaps, histograms and correlation plots from them.

        Filenames in SOEC_data_folder encode each pattern's position in the scan grid as
        two zero-padded indices; num_cols/num_rows and the row/col loop below locate
        each pixel's file from those indices. An existing refinement (identified by an
        .out file already present in the pixel's working directory) is reused rather
        than re-run unless rerun_refinements is True; remake_plots controls whether its
        plots are regenerated in that case.

        Args:
            x_axis_plotting: x-axis quantity for all plots.
            rerun_refinements: if True, re-run every pixel's refinement even if an .out
                               file already exists.
            remake_plots: if True, regenerate plots for pixels whose refinement is
                          reused rather than re-run.
            SOEC_data_folder: subfolder of raw_data/ containing this scan's .xye
                              patterns (e.g. "2024-12_SOEC4").
            make_heatmaps_rowcol: whether to generate heatmaps indexed by row/column.
            make_heatmaps_pos: whether to generate heatmaps indexed by physical
                               position.
            make_histograms: whether to generate histogram plots of the per-pixel
                             results.
            make_correlation_plots: whether to generate correlation plots between
                                    per-pixel results.
            current_collector_phase: "Ag"/"Ag_phase"/"silver" or
                                     "Pt"/"Pt_phase"/"platinum" to select which
                                     current-collector Pawley phase is tested; False to
                                     test neither.
            allow_fuel_electrode_phases: whether Ni/YSZ fuel-electrode phases are
                                         considered; must be True if
                                         allow_tetragonal_YSZ is True.
            allow_cubic_LSCF_secondary_phase: whether cubic LSCF may be tested as a
                                              secondary phase.
            allow_tetragonal_YSZ: whether tetragonal YSZ is tested alongside cubic YSZ.
            GDC_rietveld_or_pawley: "rietveld" or "pawley" - which structural model to
                                    use for GDC.
            primary_LSCF_phase: "rhombo_LSCF" or "cubic_LSCF" - which structural model
                                to use as the primary LSCF phase.
            refine_zero_error: whether to refine the zero-error term.
            starting_zero_error: starting value for the zero-error term.

        Returns:
            None (writes per-pixel refinements and diagnostic plots to the working
            directory as a side effect).

        Raises:
            AssertionError: if allow_tetragonal_YSZ is True while
                            allow_fuel_electrode_phases is False, or if
                            starting_zero_error, refine_zero_error, primary_LSCF_phase,
                            or current_collector_phase is invalid.
        """
        
        # check inputs
        assert allow_fuel_electrode_phases or (not allow_fuel_electrode_phases and not allow_tetragonal_YSZ), "allow_fuel_electrode_phases must be True if allow_tetragonal_YSZ is True"
        assert isinstance(starting_zero_error,int) or isinstance(starting_zero_error,float), "starting_zero_error must be a number"
        assert isinstance(refine_zero_error,bool), "refine_zero_error must be a boolean"
        assert primary_LSCF_phase in ["cubic_LSCF","rhombo_LSCF"], "primary_LSCF_phase must be 'cubic_LSCF' or 'rhombo_LSCF'"
        if isinstance(current_collector_phase,bool):
            assert not current_collector_phase, "current_collector_phase must be specified"
            current_collector_phase = None
        if current_collector_phase is not None:
            assert current_collector_phase in ["Ag","Ag_phase","Pt","Pt_phase","silver","platinum"], "current_collector_phase must be silver or platinum not {}".format(current_collector_phase)
            if current_collector_phase in ["Ag","Ag_phase","silver"]:
                allow_Ag_pawley = True
            else:
                allow_Ag_pawley = False
            if current_collector_phase in ["Pt","Pt_phase","platinum"]:
                allow_Pt_pawley = True
            else:
                allow_Pt_pawley = False

        # gather every .xye pattern for this scan; filenames encode the pattern's
        # position in the grid as two zero-padded indices, used below to work out
        # the grid dimensions and to look up each (row, col) pair's file
        filenames = [
            r"{}/{}/{}".format(global_data_path,SOEC_data_folder,f) 
            for f in os.listdir(r"{}\{}".format(global_data_path,SOEC_data_folder)) 
            if f.endswith(".xye")
        ]

        SOEC_working_directory = self.working_directory + r"/{}_analysis".format(SOEC_data_folder)
        if not os.path.exists(SOEC_working_directory):
            os.makedirs(SOEC_working_directory)

        num_cols = len([i for i in filenames if "s01" in i.split("/")[-1]])
        num_rows = len(set([i.split("/")[-1].split("_")[2] for i in filenames]))

        # per-pixel fit-quality metrics
        run_time = np.full((num_rows, num_cols), None, dtype=object) # seconds
        
        Rwp_array = np.full((num_rows, num_cols), None, dtype=object)
        gof_array = np.full((num_rows, num_cols), None, dtype=object)

        # rhombohedral LSCF Rietveld outputs (lattice params, weight percent, tilt, etc.)
        rhombo_LSCF_ab = np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_c = np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_unit_cell_volume = np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_weight_percent = np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_tilt_angle = np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_cubic_metric = np.full((num_rows, num_cols), None, dtype=object)
        
        # cubic LSCF, GDC and YSZ lattice parameters
        cubic_LSCF_LP = np.full((num_rows, num_cols), None, dtype=object)
        
        GDC_cubic_LP = np.full((num_rows, num_cols), None, dtype=object)
        
        YSZ_cubic_LP = np.full((num_rows, num_cols), None, dtype=object)

        # Ni:NiO weight-percent ratio (fuel-electrode redox state)
        Ni_NiO_ratio = np.full((num_rows, num_cols), None, dtype=object)

        # which phases were assigned at this pixel (1/0 flags)
        GDC_phase_present =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_present =  np.full((num_rows, num_cols), None, dtype=object)
        cubic_YSZ_present =  np.full((num_rows, num_cols), None, dtype=object)
        tetragonal_YSZ_present =  np.full((num_rows, num_cols), None, dtype=object)
        Ni_present =  np.full((num_rows, num_cols), None, dtype=object)
        Fe3O4_present =  np.full((num_rows, num_cols), None, dtype=object)
        Co3O4_present =  np.full((num_rows, num_cols), None, dtype=object)
        CoFe3O4_present =  np.full((num_rows, num_cols), None, dtype=object)
        Co_Fe_rocksalt_present =  np.full((num_rows, num_cols), None, dtype=object)
        NiO_present =  np.full((num_rows, num_cols), None, dtype=object)
        SrO_present =  np.full((num_rows, num_cols), None, dtype=object)
        rhombo_LSCF_present =  np.full((num_rows, num_cols), None, dtype=object)
        cubic_LSCF_present =  np.full((num_rows, num_cols), None, dtype=object)
        Ag_Pawley_present =  np.full((num_rows, num_cols), None, dtype=object)
        Pt_Pawley_present =  np.full((num_rows, num_cols), None, dtype=object)

        # Ag/GDC Pawley peak intensities and derived peak-intensity ratios
        Ag_Pawley_peak1_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        Ag_Pawley_peak2_intensity =  np.full((num_rows, num_cols), None, dtype=object)

        GDC_Pawley_peak1_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_peak2_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_peak3_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_peak4_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_peak5_intensity =  np.full((num_rows, num_cols), None, dtype=object)
        
        GDC_Pawley_peak1_2_ratio =  np.full((num_rows, num_cols), None, dtype=object)
        GDC_Pawley_peak1_3_ratio =  np.full((num_rows, num_cols), None, dtype=object)

        # background quality (integrated background, normalised to peak intensity)
        integrated_background = np.full((num_rows, num_cols), None, dtype=object)
        integrated_background_normalized = np.full((num_rows, num_cols), None, dtype=object)

        # per-phase Rietveld scale factors
        scale_factor_LSCF_rhombo = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_LSCF_cubic = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_GDC = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_cubic_YSZ = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_tetragonal_YSZ = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_Ni = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_NiO = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_Co_Fe_rocksalt = np.full((num_rows, num_cols), None, dtype=object)
        scale_factor_SrO = np.full((num_rows, num_cols), None, dtype=object)

        # refined zero error (instrumental offset)
        zero_error = np.full((num_rows, num_cols), None, dtype=object)

        for row in range(0,num_rows):
            for col in range(0,num_cols):
                
                # get the filename
                poss_filenames = [
                    i for i in filenames if (
                        (
                            i.split("/")[-1].split("_")[2].endswith(
                                "s"+"".join(["0"] * (2-len(str(row+1)))) + str(row+1))
                        ) and (
                            i.split("/")[-1].split("_")[3].endswith(
                            "".join(["0"] * (5-len(str(col)))) +  str(col)
                            )
                        ) 
                    )
                ]
                if not len(poss_filenames) == 1:
                    raise Exception(
                        "{} files found for row {} and column {}: {}".format(len(poss_filenames),row, col, poss_filenames)
                    )
                filename = poss_filenames[0]
                
                position_descriptor = r"/{}_{}_{}".format(
                    filename.split("/")[-1].split("_")[0], 
                    str(int(filename.split("/")[-1].split("_")[2].replace("s",""))), 
                    str(int(filename.split("/")[-1].split("_")[3].replace("s",""))),
                )
                working_directory = SOEC_working_directory + position_descriptor

                print(f"Current location: {position_descriptor}.")

                # check working directory exists
                if not os.path.exists(working_directory):
                    os.makedirs(working_directory)

                # run the analysis
                out_filenames = [i for i in os.listdir(working_directory) if i.endswith(".out")]
                assert len(out_filenames) <= 1, "{} files found in working directory".format(len(out_filenames))
                if rerun_refinements or len(out_filenames) == 0:
                    self.automate_SOEC_analysis(
                        data_path=filename,
                        working_directory=working_directory,
                        x_axis_plotting=x_axis_plotting,
                        allow_cubic_LSCF_secondary_phase=allow_cubic_LSCF_secondary_phase,
                        allow_Ni_YSZ=allow_fuel_electrode_phases,
                        allow_Ag_pawley=allow_Ag_pawley,
                        allow_Pt_pawley=allow_Pt_pawley,
                        allow_tetragonal_YSZ=allow_tetragonal_YSZ,
                        GDC_rietveld_or_pawley=GDC_rietveld_or_pawley, # is GDC handled via Rietveld or Pawley refinement
                        primary_LSCF_phase=primary_LSCF_phase,
                        refine_zero_error=refine_zero_error,
                        starting_zero_error=starting_zero_error,
                    )
                else:
                    if remake_plots:
                        filename_out = working_directory + "\\" + [i for i in os.listdir(working_directory) if i.endswith(".out")][0]
                        assert os.path.exists(filename_out), "Refinement failed - output file does not exist at {}".format(filename_out)
                        self.make_all_plots(
                            filename_out,
                            xyd_file="/".join(working_directory.split("/")[-2:]) + "\\" + out_filenames[0].replace(".out","_analysis.xyd"),
                            tickfiles=["/".join(working_directory.split("/")[-2:]) + "\\" + i for i in os.listdir(working_directory) if i.endswith(".ticks")],
                        )

                #populate arrays
                out_filenames = [i for i in os.listdir(working_directory) if i.endswith(".out")]
                if not len(out_filenames) == 1:
                    raise Exception(
                        "{} files found in working directory {}".format(len(out_filenames),working_directory)
                    )
                with open(working_directory + "/" + out_filenames[0], "r") as f:
                    text = f.read() 
                    split_text = text.split("#ifdef")
                    rhombo_LSCF_phase = [i for i in split_text if i.strip().startswith("rhombo_LSCF")][0]

                    #check existence of phases
                    phases = [
                        "GDC_phase","GDC_Pawley","cubic_YSZ_phase","tetragonal_YSZ_phase","Ni_phase",
                        "Fe3O4_phase","Co3O4_phase","CoFe3O4_phase",
                        "NiO_phase","Co_Fe_rocksalt","Ag_Pawley","Pt_Pawley",
                        "SrO_phase","rhombo_LSCF","cubic_LSCF",
                    ]
                    present_arrays = [
                        GDC_phase_present,GDC_Pawley_present,cubic_YSZ_present,tetragonal_YSZ_present,Ni_present,
                        Fe3O4_present,Co3O4_present,CoFe3O4_present,
                        NiO_present,Co_Fe_rocksalt_present,Ag_Pawley_present,Pt_Pawley_present,
                        SrO_present,rhombo_LSCF_present,cubic_LSCF_present,
                    ]
                    for num,phase in enumerate(phases):
                        if (f"'#define {phase}" in text) or (phase not in text):
                            present_arrays[num][row,col] = 0
                        else:
                            present_arrays[num][row,col] = 1

                    # integrate background from fit
                    lines_bkg = text.split("_BACKGROUND_DEFINITION")[1]
                    isolated_lines_bkg = (
                        lines_bkg.replace("'","").replace("END","").replace("FINISH","").replace("@","").replace("bkg","")
                    )
                    background_params = [float(i.split("`_")[0]) for i in isolated_lines_bkg.split()]
                    xyd_data = np.loadtxt(
                        (
                            working_directory + "\\" 
                            + out_filenames[0].replace(".out","_analysis.xyd")
                        ).replace("/","\\")
                    ).T
                    integrated_background[row,col] = self.__integrate_Chebyshev_background(
                        xyd_data[0],
                        background_params
                    )
                    integrated_background_normalized[row,col] = integrated_background[row,col] / max(xyd_data[1])

                    # get zero error
                    zero_error[row,col] = float(
                        re.search(r"Zero_Error\([^,]*,\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)(?:`_[\d.eE+-]+)?\)", split_text[0]).group(1)
                    )

                    #get GDC lattice parameter
                    if GDC_phase_present[row,col] or GDC_Pawley_present[row,col]:
                        phase_name = "GDC_phase"
                        if GDC_Pawley_present[row,col]:
                            phase_name = "GDC_Pawley"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        phase_section_lines = phase_section.split("\n")
                        phase_section_line = [
                            i for i in phase_section_lines 
                            if "Cubic(" in i
                        ][0]
                        GDC_cubic_LP[row,col] = float(phase_section_line.split()[2].split("`_")[0])

                    #get cubic 8YSZ lattice parameter
                    if cubic_YSZ_present[row,col]:
                        phase_name = "cubic_YSZ_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        phase_section_lines = phase_section.split("\n")
                        phase_section_line = [
                            i for i in phase_section_lines 
                            if "Cubic(" in i
                        ][0]
                        YSZ_cubic_LP[row,col] = float(phase_section_line.split()[2].split("`_")[0])

                    # get scale factors
                    if rhombo_LSCF_present[row,col]:
                        phase_name = "rhombo_LSCF"
                        scale_factor_name = phase_name + "_scale_factor"
                        assert rhombo_LSCF_phase.count(scale_factor_name) == 1
                        scale_factor_LSCF_rhombo[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', rhombo_LSCF_phase)[0]
                        )
                        del phase_name
                        del scale_factor_name
                    if cubic_LSCF_present[row,col]:
                        phase_name = "cubic_LSCF"
                        scale_factor_name = phase_name + "_scale_factor"
                        cubic_phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(cubic_phase_sections) == 1
                        cubic_phase_section = cubic_phase_sections[0]
                        assert cubic_phase_section.count(scale_factor_name) == 1
                        scale_factor_LSCF_cubic[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', cubic_phase_section)[0]
                        )
                        del scale_factor_name
                    if GDC_phase_present[row,col]:
                        phase_name = "GDC_phase"
                        scale_factor_name = phase_name + "_scale_factor"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_GDC[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if cubic_YSZ_present[row,col]:
                        phase_name = "cubic_YSZ_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_cubic_YSZ[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if tetragonal_YSZ_present[row,col]:
                        phase_name = "tetragonal_YSZ_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_tetragonal_YSZ[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if Ni_present[row,col]:
                        phase_name = "Ni_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_Ni[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if NiO_present[row,col]:
                        phase_name = "NiO_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_NiO[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if Co_Fe_rocksalt_present[row,col]:
                        phase_name = "Co_Fe_rocksalt"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_Co_Fe_rocksalt[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name
                    if SrO_present[row,col]:
                        phase_name = "SrO_phase"
                        phase_sections = [i for i in split_text if i.strip().startswith(phase_name)]
                        assert len(phase_sections) == 1
                        phase_section = phase_sections[0]
                        scale_factor_name = phase_name + "_scale_factor"
                        assert phase_section.count(scale_factor_name) == 1
                        scale_factor_SrO[row,col] = float(
                            re.findall(f'scale\s{scale_factor_name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', phase_section)[0]
                        )
                        del phase_name
                        del phase_section
                        del phase_sections
                        del scale_factor_name

                    # get cubic LSCF lattice parameter
                    if bool(cubic_LSCF_present[row,col]):
                        cubic_phase_section 
                        poss_cubic_LSCF_LP_lines = [i for i in cubic_phase_section.split("\n") if i.strip().startswith("Cubic(")]
                        assert len(poss_cubic_LSCF_LP_lines) == 1
                        cubic_LSCF_LP_line = poss_cubic_LSCF_LP_lines[0]
                        cubic_LSCF_LP[row,col] = float(cubic_LSCF_LP_line.split()[2].split("`_")[0])

                    # get Ni:NiO weight percent ratio
                    if bool(NiO_present[row,col]) and bool(Ni_present[row,col]):
                        # find sections
                        Ni_section = [i for i in split_text if ("Ni_phase" in i and "define Ni_phase" not in i and "C_matrix_normalized" not in i)]
                        assert len(Ni_section) == 1
                        Ni_section = Ni_section[0]
                        NiO_section = [i for i in split_text if ("NiO_phase" in i and "define NiO_phase" not in i and "C_matrix_normalized" not in i)]
                        assert len(NiO_section) == 1
                        NiO_section = NiO_section[0]

                        # get weight percents
                        wp_matches = re.findall('weight_percent\s+(\d+\.?\d*)', Ni_section)
                        if len(wp_matches) != 1:
                            raise ValueError(f"Expected exactly one occurrence, but found {len(wp_matches)}")
                        Ni_wp = float(wp_matches[0].strip())
                        wp_matches = re.findall('weight_percent\s+(\d+\.?\d*)', NiO_section)
                        if len(wp_matches) != 1:
                            raise ValueError(f"Expected exactly one occurrence, but found {len(wp_matches)}")
                        NiO_wp = float(wp_matches[0].strip())
                        del wp_matches

                        # add to array
                        if round(Ni_wp,2) != 0 and round(NiO_wp,2) != 0:
                            Ni_NiO_ratio[row,col] = Ni_wp/NiO_wp

                    #get rwp
                    rwp = float( re.findall("r_wp  [0-9.]*",text)[0].split()[1] )
                    assert rwp > 0, "Error: rwp = {}".format(rwp)
                    Rwp_array[row,col] = rwp

                    #get gof
                    gof = float( re.findall("gof  [0-9.]*",text)[0].split()[1] )
                    assert gof > 0, "Error: gof = {}".format(gof)
                    gof_array[row,col] = gof

                    # get Ag Pawley phase peak intensities
                    if allow_Ag_pawley and Ag_Pawley_present[row,col] == 1:
                        Ag_Pawley_peak1_intensity[row,col] = float(
                            re.findall(r"Ag_Pawley_first_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        Ag_Pawley_peak2_intensity[row,col] = float(
                            re.findall(r"Ag_Pawley_second_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )

                    # get GDC Pawley phase peak intensities
                    if GDC_rietveld_or_pawley.lower() == "pawley" and GDC_Pawley_present[row,col] == 1:
                        GDC_Pawley_peak1_intensity[row,col] = float(
                            re.findall(r"GDC_Pawley_first_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        GDC_Pawley_peak2_intensity[row,col] = float(
                            re.findall(r"GDC_Pawley_second_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        GDC_Pawley_peak3_intensity[row,col] = float(
                            re.findall(r"GDC_Pawley_third_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        GDC_Pawley_peak4_intensity[row,col] = float(
                            re.findall(r"GDC_Pawley_fourth_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        GDC_Pawley_peak5_intensity[row,col] = float(
                            re.findall(r"GDC_Pawley_fifth_peak_intensity\s+(\d+)", text)[0].split("`_")[0]
                        )
                        if GDC_Pawley_peak2_intensity[row,col] != 0:
                            GDC_Pawley_peak1_2_ratio[row,col] = (
                                GDC_Pawley_peak1_intensity[row,col] / GDC_Pawley_peak2_intensity[row,col]
                            )
                        if GDC_Pawley_peak3_intensity[row,col] != 0:
                            GDC_Pawley_peak1_3_ratio[row,col] = (
                                GDC_Pawley_peak1_intensity[row,col] / GDC_Pawley_peak3_intensity[row,col]
                            )

                    # get LSCF params
                    if "'#define rhombo_LSCF" not in text:

                        # get weight percent
                        wp_matches = re.findall('weight_percent\s+(\d+\.?\d*)', rhombo_LSCF_phase)
                        if len(wp_matches) != 1:
                            raise ValueError(f"Expected exactly one occurrence, but found {len(wp_matches)}")
                        rhombo_LSCF_weight_percent[row,col] = float(wp_matches[0].strip())

                        # record LSCF LPs if scale factor above a threshold
                        if scale_factor_LSCF_rhombo[row,col] > 1e-6: 

                            # get lattice params
                            poss_rhombo_LSCF_LP_lines = [i for i in rhombo_LSCF_phase.split("\n") if i.strip().startswith("Hexagonal(")]
                            if not len(poss_rhombo_LSCF_LP_lines) == 1:
                                raise Exception(
                                    "{} poss rhombo LSCF lines at row{} and column{}".format(
                                        len(poss_rhombo_LSCF_LP_lines),row, col
                                    )
                                )
                            rhombo_LSCF_LP_line = (
                                poss_rhombo_LSCF_LP_lines[0].strip().replace(")","").replace("Hexagonal(","").replace("ab_rhombo_LSCF","").replace("c_rhombo_LSCF","").strip()
                            )
                            rhombo_LSCF_ab[row,col] = float(
                                rhombo_LSCF_LP_line.split()[0].split("`")[0]
                            )
                            rhombo_LSCF_c[row,col] = float(
                                rhombo_LSCF_LP_line.split()[5].split("`")[0]
                            )
                            possible_LSCF_volumes = re.search("volume\s+(\d+\.?\d*)", rhombo_LSCF_phase)
                            rhombo_LSCF_unit_cell_volume[row,col] = float(
                                possible_LSCF_volumes[0].replace("volume","").strip()
                            )
                            rhombo_LSCF_cubic_metric[row,col] = (
                                np.sqrt(6)*rhombo_LSCF_ab[row,col]/rhombo_LSCF_c[row,col]
                            )
                        
                        # record LSCF tilt angle if scale factor above a threshold
                        if scale_factor_LSCF_rhombo[row,col] > 1e-5: 

                            #get tilt angle
                            if "oct_tilt_angle_deviation" in rhombo_LSCF_phase:
                                oct_tilt_angle_deviation = float(
                                    re.findall("oct_tilt_angle_deviation = 180 - oct_tilt_angle; :\s+(\d+\.?\d*)", rhombo_LSCF_phase)[0].strip()
                                )
                                rhombo_LSCF_tilt_angle[row,col] = oct_tilt_angle_deviation
                            else:
                                rhombo_LSCF_tilt_angle[row,col] = None

                        # record run time
                        log_files = [i for i in os.listdir(working_directory) if i.endswith(".log")]
                        assert len(log_files) == 1, "{} log files found in working directory {}".format(len(log_files),working_directory)
                        log_file = log_files[0]
                        with open(log_file, 'r') as f_log:
                            log_text = f_log.read()
                            log_text_lines = log_text.split("\n")
                        if "since start of automation" in log_text:
                            run_time[row, col] = float(next(line for line in log_text_lines if "since start of automation" in line).split()[-2])

        # Make plots
        if make_heatmaps_pos or make_heatmaps_rowcol or make_histograms:
            local_arrays = [
                rhombo_LSCF_ab, rhombo_LSCF_c, 
                rhombo_LSCF_weight_percent, rhombo_LSCF_tilt_angle,
                rhombo_LSCF_present,rhombo_LSCF_unit_cell_volume,
                rhombo_LSCF_cubic_metric,
                cubic_LSCF_present,
                cubic_LSCF_LP,
                np.array(cubic_LSCF_LP, dtype=float)**3,
                Ni_NiO_ratio,
                Rwp_array, 
                gof_array,
                cubic_YSZ_present, 
                tetragonal_YSZ_present,
                Fe3O4_present, Co3O4_present, CoFe3O4_present,
                Co_Fe_rocksalt_present,
                NiO_present,SrO_present,
                integrated_background,integrated_background_normalized,
                scale_factor_LSCF_rhombo,
                scale_factor_LSCF_cubic,scale_factor_LSCF_cubic, # second is logarithm
                scale_factor_cubic_YSZ,
                scale_factor_Ni,
                scale_factor_NiO,
                scale_factor_Co_Fe_rocksalt,
                scale_factor_SrO,
                GDC_cubic_LP,
                YSZ_cubic_LP,
                run_time,
                zero_error,
            ]
            descriptors =  [
                "rhombo_LSCF_ab", "rhombo_LSCF_c", "rhombo_LSCF_wp","rhombo_LSCF_tilt_angle",
                "rhombo_LSCF","rhombo_LSCF_unit_cell_volume","rhombo_LSCF_cubic_metric",
                "cubic_LSCF_present",
                "cubic_LSCF_LP",
                "cubic_LSCF_volume",
                "Ni-over-NiO",
                "Rwp",
                "gof",
                "cubic_YSZ",
                "tetragonal_YSZ",
                "Fe3O4","Co3O4","CoFe3O4",
                "Co_Fe_rocksalt",
                "NiO","SrO",
                "integrated_background","integrated_background_normalized",
                "scale_factor_LSCF_rhombo",
                "scale_factor_LSCF_cubic","scale_factor_LSCF_cubic", # second is logarithm
                "scale_factor_cubic_YSZ",
                "scale_factor_Ni",
                "scale_factor_NiO",
                "scale_factor_Co_Fe_rocksalt",
                "scale_factor_SrO",
                "GDC_cubic_LP",
                "YSZ_cubic_LP",
                "run_time",
                "zero_error",
            ]
            colourbar_label =  [
                "ab (Å)", "c (Å)", "wt%","Tilt angle (°)",None,"Unit cell volume (Å$^3$)",None,
                None,
                "LSCF LP (Å)",
                "Unit cell volume (Å$^3$)",
                None,
                "Rwp (%)",
                "Goodness-of-Fit",
                None,
                None,None,None,
                None,
                None,None,
                None,None,None,
                "Rhombohedral LSCF scale factor",
                "Cubic LSCF scale factor","Cubic LSCF scale factor", # second is logarithm
                "YSZ scale factor",
                "Ni scale factor",
                "NiO scale factor",
                "(Co,Fe)O scale factor",
                "SrO scale factor",
                "GDC LP (Å)","YSZ LP (Å)",
                "analysis time (seconds)",
                "Zero error (°)",
            ]
            is_logarithmic = [
                False, False, False, False, False, False, False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False, False, False,
                False,
                False, False,
                False, False,False,
                False,
                False,True, # LSCF cubic, 2nd is logarithm
                False,
                False,
                False,
                False,
                False,
                False, False,
                False,
                False,
            ]
            if allow_Ag_pawley:
                local_arrays.append(Ag_Pawley_present)
                local_arrays.append(Ag_Pawley_peak1_intensity)
                local_arrays.append(Ag_Pawley_peak2_intensity)
                descriptors.append("Ag_Pawley")
                descriptors.append("Ag_Pawley_peak1_intensity")
                descriptors.append("Ag_Pawley_peak2_intensity")
                colourbar_label.append("Ag present")
                colourbar_label.append("Ag peak intensity 1")
                colourbar_label.append("Ag peak intensity 2")
                is_logarithmic.extend([False, False, False])
            if allow_Pt_pawley:
                local_arrays.append(Pt_Pawley_present)
                descriptors.append("Pt_Pawley")
                colourbar_label.append("Pt_Pawley")
                is_logarithmic.extend([False])
            if GDC_rietveld_or_pawley.lower() == "pawley":
                local_arrays.append(GDC_Pawley_present)
                local_arrays.append(GDC_Pawley_peak1_intensity)
                local_arrays.append(GDC_Pawley_peak2_intensity)
                local_arrays.append(GDC_Pawley_peak3_intensity)
                local_arrays.append(GDC_Pawley_peak4_intensity)
                local_arrays.append(GDC_Pawley_peak5_intensity)
                local_arrays.append(GDC_Pawley_peak1_2_ratio)
                local_arrays.append(GDC_Pawley_peak1_3_ratio)
                descriptors.append("GDC_Pawley")
                descriptors.append("GDC_Pawley_peak1_intensity")
                descriptors.append("GDC_Pawley_peak2_intensity")
                descriptors.append("GDC_Pawley_peak3_intensity")
                descriptors.append("GDC_Pawley_peak4_intensity")
                descriptors.append("GDC_Pawley_peak5_intensity")
                descriptors.append("GDC_Pawley_peak1_2_ratio")
                descriptors.append("GDC_Pawley_peak1_3_ratio")
                colourbar_label.append("GDC present")
                colourbar_label.append("GDC peak intensity 1")
                colourbar_label.append("GDC peak intensity 2")
                colourbar_label.append("GDC peak intensity 3")
                colourbar_label.append("GDC peak intensity 4")
                colourbar_label.append("GDC peak intensity 5")
                colourbar_label.append("GDC peak 1:2 ratio")
                colourbar_label.append("GDC peak 1:3 ratio")
                is_logarithmic.extend([False, False, False, False, False, False, False, False])
            elif GDC_rietveld_or_pawley.lower() == "rietveld":
                local_arrays.append(GDC_phase_present)
                local_arrays.append(scale_factor_GDC)
                descriptors.append("GDC_phase")
                descriptors.append("scale_factor_GDC")
                colourbar_label.append("GDC present")
                colourbar_label.append("GDC scale factor")
                is_logarithmic.extend([False, False])
            
            for num,local_array in enumerate(local_arrays):

                # get details
                descriptor = descriptors[num]
                local_array = np.array(local_array, dtype=float)
                logarithmic = is_logarithmic[num]
                
                # make figures only if there is data
                if not np.all(np.isnan(local_array)):

                    # get filename
                    if make_heatmaps_rowcol or make_heatmaps_pos:
                        heatmap_directory = f"{SOEC_working_directory}/heatmaps"
                        if logarithmic:
                            heatmap_directory += "_logarithmic"
                        heatmap_name_without_suffix = f"{heatmap_directory}/{descriptor}_{SOEC_data_folder}"
                        if not os.path.exists(heatmap_directory):
                            os.makedirs(heatmap_directory)

                    # make heatmaps with x and y axis being row and column
                    if make_heatmaps_rowcol:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        if not logarithmic:
                            im = ax.imshow(
                                local_array, cmap='viridis', interpolation='nearest',
                                vmin=None, vmax=None,
                            )
                        else:
                            safe_array = np.ma.masked_invalid(local_array)
                            im = ax.imshow(
                                safe_array, cmap='viridis', interpolation='nearest',
                                norm=matplotlib.colors.LogNorm(
                                    vmin=np.nanmin(local_array[local_array > 0]),
                                    vmax=np.nanmax(local_array)
                                ),
                            )

                        # Create a colorbar that matches the height of the heatmap
                        from mpl_toolkits.axes_grid1 import make_axes_locatable
                        divider = make_axes_locatable(ax)
                        cax = divider.append_axes("right", size="5%", pad=0.05)  # Adjust size & padding as needed

                        # Add colorbar
                        cbar = plt.colorbar(im, cax=cax)
                        cbar.set_label('Value')

                        ax.set_title(f"Heatmap of {descriptor}")
                        ax.set_xlabel("Intra-electrode (µm)")
                        ax.set_ylabel("Inter-electrode (µm)")
                        cbar.set_label(colourbar_label[num]) 
                        fig.savefig(
                            heatmap_name_without_suffix + "_row-col.png",
                            bbox_inches='tight',
                        )
                        plt.close(fig)
                        
                    if make_heatmaps_pos:

                        num_rows, num_cols = local_array.shape  # Get dimensions of array

                        fig, ax = plt.subplots(figsize=(8, 6))
                        if not logarithmic:
                            im = ax.imshow(
                                local_array, cmap='viridis', interpolation='nearest',
                                extent=[0, num_cols * self.pixel_width, 0, num_rows * self.pixel_height], 
                                vmin=None, vmax=None,
                            )
                        else:
                            safe_array = np.ma.masked_invalid(local_array)
                            im = ax.imshow(
                                safe_array, cmap='viridis', interpolation='nearest',
                                extent=[0, num_cols * self.pixel_width, 0, num_rows * self.pixel_height], 
                                norm=matplotlib.colors.LogNorm(
                                    vmin=np.nanmin(local_array[local_array > 0]),
                                    vmax=np.nanmax(local_array)
                                ),
                            )

                        # Create a colorbar that matches the height of the heatmap
                        from mpl_toolkits.axes_grid1 import make_axes_locatable
                        divider = make_axes_locatable(ax)
                        cax = divider.append_axes("right", size="5%", pad=0.05)  # Adjust size & padding as needed

                        # Add colorbar
                        cbar = plt.colorbar(im, cax=cax)
                        cbar.set_label('Value')

                        if False:
                            ax.set_title(f"Heatmap of {descriptor}")
                        ax.set_xlabel("Intra-electrode (µm)")
                        ax.set_ylabel("Inter-electrode (µm)")
                        cbar.set_label(colourbar_label[num]) 
                        for suffix in ["png","svg"]:
                            fig.savefig(
                                heatmap_name_without_suffix + f"_position.{suffix}",
                                transparent=(suffix=="svg"),
                                bbox_inches='tight',
                            )
                        plt.close(fig)

                    if make_histograms:

                        histogram_directory = f"{SOEC_working_directory}/histo"
                        if logarithmic:
                            histogram_directory += "_logarithmic"
                        histogram_name_without_suffix = f"{histogram_directory}/{descriptor}_{SOEC_data_folder}"
                        if not os.path.exists(histogram_directory):
                            os.makedirs(histogram_directory)
                            
                        fig, ax = plt.subplots(figsize=(8, 6))
                        ax.hist(local_array[~np.isnan(local_array)], bins=50,range=None, log=logarithmic,)
                        ax.set_title(f"Histogram of {descriptor}")
                        ax.set_xlabel("Value")
                        ax.set_ylabel("Frequency")
                        for suffix in ["png","svg"]:
                            fig.savefig(
                                histogram_name_without_suffix + f"_histogram.{suffix}",
                                transparent=(suffix=="svg"),
                                bbox_inches='tight',
                            )
                        plt.close(fig)
        
        if make_correlation_plots:
            pairs = [
                [rhombo_LSCF_ab,rhombo_LSCF_c],
                [rhombo_LSCF_cubic_metric,rhombo_LSCF_unit_cell_volume],
                [scale_factor_LSCF_rhombo,rhombo_LSCF_c],
                [scale_factor_LSCF_rhombo,rhombo_LSCF_ab],
                [Rwp_array,rhombo_LSCF_ab],
                [Rwp_array,rhombo_LSCF_cubic_metric],
                [rhombo_LSCF_cubic_metric,rhombo_LSCF_tilt_angle],

                [Rwp_array,cubic_LSCF_LP],

                [scale_factor_Ni,scale_factor_NiO],
                
                [Rwp_array,scale_factor_cubic_YSZ],
                [YSZ_cubic_LP,scale_factor_cubic_YSZ],
                [Rwp_array,np.array([["Present" if value_current == 1.0 else "Absent" for value_current in row_] for row_ in cubic_YSZ_present])],

                [Rwp_array,scale_factor_GDC],

                [cubic_LSCF_LP, GDC_cubic_LP],

                [cubic_LSCF_LP, zero_error],
                [GDC_cubic_LP, zero_error ],
                [YSZ_cubic_LP, zero_error],
                
                [gof_array,scale_factor_cubic_YSZ],
                [gof_array,scale_factor_GDC],
                [gof_array,scale_factor_LSCF_cubic],
            ]
            axis_labels = [
                ["a=b (Å)","c (Å)"],
                ["Cubic metric","Unit cell volume (Å$^3$)"],
                ["Rhombo LSCF scale factor","c (Å)"],
                ["Rhombo LSCF scale factor","ab (Å)"],
                ["Rwp (%)","ab (Å)"],
                ["Rwp (%)","Cubic metric"],
                ["Cubic metric","Tilt angle (°)"], 

                ["Rwp (%)","Cubic LP (Å)"],

                ["Ni scale factor","NiO scale factor"],

                ["Rwp (%)","YSZ scale factor"],
                ["YSZ LP (Å)","YSZ scale factor"],
                ["Rwp (%)","YSZ present"],

                ["Rwp (%)","GDC scale factor"],

                ["Cubic LSCF LP (Å)","GDC cubic LP (Å)"],

                ["Cubic LSCF LP (Å)","Zero error (°)"],
                ["GDC cubic LP (Å)","Zero error (°)"],
                ["YSZ cubic LP (Å)","Zero error (°)"],

                ["GoF","YSZ scale factor"],
                ["GoF","GDC scale factor"],
                ["GoF","LSCF scale factor"],
            ]
            data_labels = [
                ["ab","c"],
                ["cubic_metric","unit_cell_volume"],
                ["rhombo_LSCF_scale_factor","c"],
                ["rhombo_LSCF_scale_factor","ab"],
                ["Rwp","ab"],
                ["Rwp","cubic_metric"],
                ["cubic_metric","tilt_angle"],

                ["Rwp","cubic_LSCF_LP"],

                ["Ni_scale_factor","NiO_scale_factor"],
                
                ["Rwp","cubic_YSZ_scale_factor"],
                ["YSZ_LP","cubic_YSZ_scale_factor"],
                ["Rwp","cubic_YSZ_present"],

                ["Rwp","GDC_scale_factor"],

                ["cubic_LSCF_LP","GDC_cubic_LP"],

                ["cubic_LSCF_LP","zero_error"],
                ["GDC_cubic_LP","zero_error"],
                ["YSZ_cubic_LP","zero_error"],

                ["gof","cubic_YSZ_scale_factor"],
                ["gof","GDC_scale_factor"],
                ["gof","LSCF_scale_factor"],
            ]
            is_logarithmic_x = [
                False,False,True,True,False,False,False,
                False,
                True,
                False,False,False,
                False,
                False,
                False,False,False,
                False,False,False,
            ]
            is_logarithmic_y = [
                False,False,False,False,False,False,False,
                False,
                True,
                True,True,False,
                False,
                False,
                False,False,False,
                False,False,False,
            ]
            for num, pair in enumerate(pairs):
                
                correlation_directory = f"{SOEC_working_directory}/correlation"
                if not os.path.exists(correlation_directory):
                    os.makedirs(correlation_directory)

                x = []
                y = []
                for row in range(0,num_rows):
                    for col in range(0,num_cols):
                        if not pair[0][row,col] is None and not pair[1][row,col] is None:
                            x.append(pair[0][row,col])
                            y.append(pair[1][row,col])
                
                fig = plt.figure(figsize=(6, 6))
                gs = GridSpec(4, 4, figure=fig, wspace=0.1, hspace=0.1)
                
                ax_scatter = fig.add_subplot(gs[1:4, 0:3])
                ax_histx = fig.add_subplot(gs[0, 0:3], sharex=ax_scatter)
                ax_histy = fig.add_subplot(gs[1:4, 3], sharey=ax_scatter)
                
                # Scatter plot
                ax_scatter.scatter(x, y, alpha=0.5)
                ax_scatter.grid()
                
                if axis_labels[num][0] == "a=b (Å)":
                    ax_scatter.plot(x, np.sqrt(6) * np.array(x), '-', label="sqrt(6)*a=c")
                    ax_scatter.legend(frameon=False)
                
                if is_logarithmic_x[num]:
                    ax_scatter.set_xscale('log')
                    
                if is_logarithmic_y[num]:
                    ax_scatter.set_yscale('log')
                
                ax_scatter.set_xlabel(axis_labels[num][0])
                ax_scatter.set_ylabel(axis_labels[num][1])
                
                # Histograms
                ax_histx.hist(x, bins=50, alpha=0.7)
                ax_histy.hist(y, bins=50, orientation='horizontal', alpha=0.7)
                ax_histx.grid(axis='x')
                ax_histy.grid(axis='y')
                
                # Remove tick labels for histograms
                ax_histx.tick_params(labelbottom=False)
                ax_histy.tick_params(labelleft=False)
                
                fig.savefig(
                    f"{correlation_directory}/correlation_{data_labels[num][0]}_{data_labels[num][1]}.png",
                    bbox_inches="tight",
                )
                fig.savefig(
                    f"{correlation_directory}/correlation_{data_labels[num][0]}_{data_labels[num][1]}.svg",
                    bbox_inches="tight",
                    transparent=True,
                )
                plt.close(fig)

            # Next generate combined correlation figure for LSCF and YSZ scale factors vs GoF
            x_gof_ysz = []
            y_ysz = []

            x_gof_lscf = []
            y_lscf = []

            for row in range(num_rows):
                for col in range(num_cols):

                    gof_val = gof_array[row, col]
                    if gof_val is None:
                        continue

                    if scale_factor_cubic_YSZ[row, col] is not None:
                        x_gof_ysz.append(gof_val)
                        y_ysz.append(scale_factor_cubic_YSZ[row, col])

                    if scale_factor_LSCF_cubic[row, col] is not None:
                        x_gof_lscf.append(gof_val)
                        y_lscf.append(scale_factor_LSCF_cubic[row, col])

            x_gof_ysz  = np.array(x_gof_ysz)
            y_ysz      = np.array(y_ysz)
            x_gof_lscf = np.array(x_gof_lscf)
            y_lscf     = np.array(y_lscf)

            # --------------------
            # Figure layout
            # --------------------

            fig = plt.figure(figsize=(7, 7))
            gs = GridSpec(4, 4, figure=fig, wspace=0.1, hspace=0.1)

            ax_scatter = fig.add_subplot(gs[1:4, 0:3])
            ax_histx   = fig.add_subplot(gs[0, 0:3], sharex=ax_scatter)
            ax_histy   = fig.add_subplot(gs[1:4, 3], sharey=ax_scatter)
            ax_legend  = fig.add_subplot(gs[0, 3])

            # --------------------
            # Colours
            # --------------------
            color_ysz  = "tab:blue"
            color_lscf = "tab:orange"

            # --------------------
            # Scatter plot
            # --------------------
            ax_scatter.scatter(
                x_gof_ysz, y_ysz,
                alpha=0.5,
                color=color_ysz,
                label="YSZ"
            )
            ax_scatter.scatter(
                x_gof_lscf, y_lscf,
                alpha=0.5,
                color=color_lscf,
                label="LSCF"
            )

            ax_scatter.set_xlabel("GoF")
            ax_scatter.set_ylabel("Scale factor")
            ax_scatter.grid()

            # --------------------
            # GoF histogram (shared)
            # --------------------
            bins_gof = np.histogram_bin_edges(
                np.concatenate([x_gof_ysz, x_gof_lscf]),
                bins=50
            )

            ax_histx.hist(
                x_gof_ysz,
                bins=bins_gof,
                histtype="step",
                linewidth=2,
                color=color_ysz
            )
            ax_histx.hist(
                x_gof_lscf,
                bins=bins_gof,
                histtype="step",
                linewidth=2,
                color=color_lscf
            )

            ax_histx.grid(axis="x")
            ax_histx.tick_params(labelbottom=False)

            # --------------------
            # Scale-factor histograms (overlaid)
            # --------------------
            bins_sf = np.histogram_bin_edges(
                np.concatenate([y_ysz, y_lscf]),
                bins=50
            )

            ax_histy.hist(
                y_ysz,
                bins=bins_sf,
                orientation="horizontal",
                histtype="step",
                linewidth=2,
                color=color_ysz
            )
            ax_histy.hist(
                y_lscf,
                bins=bins_sf,
                orientation="horizontal",
                histtype="step",
                linewidth=2,
                color=color_lscf
            )

            ax_histy.grid(axis="y")
            ax_histy.tick_params(labelleft=False)

            # --------------------
            # Legend panel (inside layout)
            # --------------------
            ax_legend.axis("off")
            handles, labels = ax_scatter.get_legend_handles_labels()
            ax_legend.legend(
                handles,
                labels,
                loc="center",
                frameon=False
            )

            # --------------------
            # Save
            # --------------------
            fig.savefig(
                f"{correlation_directory}/correlation_gof_scale_factors_combined.png",
                bbox_inches="tight"
            )
            fig.savefig(
                f"{correlation_directory}/correlation_gof_scale_factors_combined.svg",
                bbox_inches="tight",
                transparent=True
            )

            plt.close(fig)
