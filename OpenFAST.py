#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 터미널에서 mpiexec -n 24 python OpenFAST.py 로 실행해야 MPI 병렬 처리 가능함
# 환경은 Anaconda 에서 weis-env임

"""
OpenFAST/WEIS driver hardened for MPI runs on Windows:
- Only rank 0 mutates/creates YAML files; paths are broadcast to all ranks
- Defensive YAML loading (None-guard) and key creation via setdefault
- Clean, single-rank logging
- Safe fallbacks when mpi4py is not available

NOTE: If you later re-enable Rhino/HAMS steps, call them on rank 0 only
and Barrier() before proceeding, to avoid multi-process COM initialization.
"""

import os
from pathlib import Path
import pandas as pd
import yaml
from shutil import copyfile

# --- MPI setup ---------------------------------------------------------------
try:
    from mpi4py import MPI  # type: ignore
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    print(f"\nMPI Process {rank}/{size} started")
except Exception:
    comm = None
    rank = 0
    size = 1
    print("MPI not available, running in serial mode")


def bcast(value, root: int = 0):
    if comm is None or size == 1:
        return value
    return comm.bcast(value, root=root)


def barrier():
    if comm is not None and size > 1:
        comm.Barrier()


def rprint(*args, **kwargs):
    if rank == 0:
        print(*args, **kwargs)


# --- Core run ---------------------------------------------------------------

def run_OpenFAST(
    fname_wt_input: str,
    fname_modeling_options: str,
    fname_analysis_options: str,
    DesignVar,
    PotFile_Dir: str,
    case: str,
):
    from weis import weis_main  # import here to keep module import costs low on all ranks

    # rank 0 prepares inputs and new file paths
    if rank == 0:
        fname_wt_input_New = update_wt_input(fname_wt_input, DesignVar, case)
        fname_modeling_options_New = update_modeling_options(
            fname_modeling_options, PotFile_Dir, case
        )
        fname_analysis_options_New = update_analysis_options(
            fname_analysis_options, case
        )
        rprint(f"Starting WEIS analysis with {size} processes")
        rprint("Input files:")
        rprint(f"  WT Input:         {fname_wt_input_New}")
        rprint(f"  Modeling Options: {fname_modeling_options_New}")
        rprint(f"  Analysis Options: {fname_analysis_options_New}")
    else:
        fname_wt_input_New = None
        fname_modeling_options_New = None
        fname_analysis_options_New = None

    # broadcast file paths to all ranks, then sync to ensure files exist
    fname_wt_input_New = bcast(fname_wt_input_New)
    fname_modeling_options_New = bcast(fname_modeling_options_New)
    fname_analysis_options_New = bcast(fname_analysis_options_New)
    barrier()

    # run WEIS on all ranks (distributed inside WEIS/OpenMDAO/etc.)
    try:
        wt_opt, modeling_options, opt_options = weis_main(
            fname_wt_input_New, fname_modeling_options_New, fname_analysis_options_New
        )
        rprint("WEIS analysis completed successfully")
        return wt_opt, modeling_options, opt_options
    except Exception as e:
        rprint(f"Error during WEIS analysis: {e}")
        # Ensure collective abort so other ranks don't hang
        if comm is not None and size > 1:
            try:
                comm.Abort(1)
            except Exception:
                pass
        raise


# --- YAML helpers -----------------------------------------------------------

def _safe_load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError(f"YAML file appears empty or invalid: {path}")
    return data


def _safe_dump_yaml(path: str, data):
    # ensure parent exists
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def update_wt_input(fname_wt_input: str, DesignVars, case: str) -> str:
    D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons, R_MainOffset = DesignVars

    wt_input = _safe_load_yaml(fname_wt_input)
    rprint("testing")

    # Defensive key creation
    comps = wt_input.setdefault("components", {})
    fp = comps.setdefault("floating_platform", {})
    joints = fp.setdefault("joints", [{} for _ in range(8)])
    members = fp.setdefault("members", [{} for _ in range(8)])

    # Joints locations
    joints[0].setdefault("location", [0.0, 0.0, 0.0])
    joints[1].setdefault("location", [0.0, 0.0, 0.0])
    joints[2].setdefault("location", [0.0, 0.0, 0.0])
    joints[3].setdefault("location", [0.0, 0.0, 0.0])
    joints[4].setdefault("location", [0.0, 0.0, 0.0])
    joints[5].setdefault("location", [0.0, 0.0, 0.0])
    joints[6].setdefault("location", [0.0, 0.0, 0.0])
    joints[7].setdefault("location", [0.0, 0.0, 0.0])

    joints[0]["location"] = [0.0, 0.0, -H_Draft]
    joints[1]["location"] = [0.0, 0.0, H_Freeboard]
    joints[2]["location"] = [R_MainOffset, 3.14159265, -H_Draft]
    joints[3]["location"] = [R_MainOffset, 3.14159265, H_Freeboard]
    joints[4]["location"] = [R_MainOffset, 1.0471976, -H_Draft]
    joints[5]["location"] = [R_MainOffset, 1.0471976, H_Freeboard]
    joints[6]["location"] = [R_MainOffset, -1.0471976, -H_Draft]
    joints[7]["location"] = [R_MainOffset, -1.0471976, H_Freeboard]

    # Members
    # members[0]: main column
    m0 = members[0].setdefault("outer_shape", {}).setdefault("outer_diameter", {})
    m0["values"] = [D_MainCol, D_MainCol]
    members[0].setdefault("axial_joints", [{}, {"grid": 0.0}])
    members[0]["axial_joints"][1]["grid"] = H_Pontoons / (H_Draft + H_Freeboard)

    # members[1..3]: offset columns
    m1 = members[1].setdefault("outer_shape", {}).setdefault("outer_diameter", {})
    m1["values"] = [D_OffsetCol, D_OffsetCol]
    for idx in (1, 2, 3):
        members[idx].setdefault("axial_joints", [{}, {"grid": 0.0}])
        members[idx]["axial_joints"][1]["grid"] = H_Pontoons / (H_Draft + H_Freeboard)

    # members[7]: pontoons
    m7 = members[7].setdefault("outer_shape", {}).setdefault("outer_diameter", {})
    m7["values"] = [D_Pontoons, D_Pontoons]

    # Write to case-specific file (do not overwrite original)
    fname_wt_input_Opt = fname_wt_input.replace(".yaml", f"_{case}.yaml")
    copyfile(fname_wt_input, fname_wt_input_Opt)  # keep full structure/comments if any
    _safe_dump_yaml(fname_wt_input_Opt, wt_input)

    return fname_wt_input_Opt


def update_modeling_options(fname_modeling_options: str, PotFile_Dir: str, case: str) -> str:
    fname_modeling_options_Opt = fname_modeling_options.replace(".yaml", f"_{case}.yaml")
    copyfile(fname_modeling_options, fname_modeling_options_Opt)

    modeling_options = _safe_load_yaml(fname_modeling_options_Opt)

    of = modeling_options.setdefault("OpenFAST", {})
    hd = of.setdefault("HydroDyn", {})
    hd["PotFile"] = os.path.join(PotFile_Dir, "semi")

    _safe_dump_yaml(fname_modeling_options_Opt, modeling_options)
    return fname_modeling_options_Opt


def update_analysis_options(fname_analysis_options: str, case: str) -> str:
    fname_analysis_options_Opt = fname_analysis_options.replace(".yaml", f"_{case}.yaml")
    copyfile(fname_analysis_options, fname_analysis_options_Opt)

    analysis_options = _safe_load_yaml(fname_analysis_options_Opt)

    out_dir = Path("../output") / case
    analysis_options.setdefault("general", {})
    analysis_options["general"]["folder_output"] = str(out_dir)
    analysis_options["general"]["fname_output"] = f"{case}"

    out_dir.mkdir(parents=True, exist_ok=True)
    _safe_dump_yaml(fname_analysis_options_Opt, analysis_options)
    return fname_analysis_options_Opt

def copy_wind_Dir(case):
    if case != '22MW_Floater_case_0':
        import shutil
        wind_Dir = os.path.join("22MW_FOWT", "output", "22MW_Floater_case_0", "openfast_runs", "rank_0", "wind")
        shutil.copytree(wind_Dir,
                        os.path.join("22MW_FOWT", "output", case, "openfast_runs", "rank_0", "wind"))

# --- Script entry -----------------------------------------------------------
if __name__ == "__main__":
    mode = 'single' # or 'batch'
    if mode == 'single':
        run_dir = os.path.dirname(os.path.realpath(__file__))
        fname_wt_input = os.path.join(run_dir, "22MW_FOWT", "input", "22MW_RWT_Geometry.yaml")
        fname_modeling_options = os.path.join(run_dir, "22MW_FOWT", "input", "Modeling_Options_Inputs.yaml")
        fname_analysis_options = os.path.join(run_dir, "22MW_FOWT", "input", "Analysis_Options_Inputs.yaml")

        # If you use candidates_solutions.csv later, uncomment the loop section accordingly
        # candidate_list = pd.read_csv('candidates_solutions.csv')

        # Baseline single case        ################################
        D_MainCol = 11.6406           #                              #
        D_OffsetCol = 10.1517         #                              #
        D_Pontoons = 8.1602           #         여기를 바꿔            #
        H_Freeboard = 14.0597         #                              #
        H_Draft = 26.4572             #                              #
        H_Pontoons = 10.0318          #                              #
        R_MainOffset = 77.3258        ################################
        DesignVars = [
            D_MainCol,
            D_OffsetCol,
            D_Pontoons,
            H_Freeboard,
            H_Draft,
            H_Pontoons,
            R_MainOffset,
        ]

        case = "22MW_Floater_case_0"
        PotFile_Dir = os.path.join("22MW_FOWT", "input", "Hydrodata", case)

        # Run OpenFAST/WEIS
        run_OpenFAST(
            fname_wt_input,
            fname_modeling_options,
            fname_analysis_options,
            DesignVars,
            PotFile_Dir,
            case,
        )

    # --- Example for multi-candidate batch (ensure rank 0-only pre-processing) ---
    elif mode == 'batch':
        run_dir = os.path.dirname(os.path.realpath(__file__))
        fname_wt_input = os.path.join(run_dir, "22MW_FOWT", "input", "22MW_RWT_Geometry.yaml")
        fname_modeling_options = os.path.join(run_dir, "22MW_FOWT", "input", "Modeling_Options_Inputs.yaml")
        fname_analysis_options = os.path.join(run_dir, "22MW_FOWT", "input", "Analysis_Options_Inputs.yaml")

        candidate_list = pd.read_csv('candidates_solutions.csv')
        input_Dir = os.path.join(run_dir, "22MW_FOWT", "input")
        HAMS_Dir = os.path.join("PotFile_generator", "HAMS")


        for i in range(len(candidate_list)):
            D_MainCol = float(candidate_list['D_MainCol'][i])
            D_OffsetCol = float(candidate_list['D_OffsetCol'][i])
            D_Pontoons = float(candidate_list['D_Pontoons'][i])
            H_Freeboard = float(candidate_list['H_Freeboard'][i])
            H_Draft = float(candidate_list['H_Draft'][i])
            H_Pontoons = float(candidate_list['H_Pontoons'][i])
            R_MainOffset= float(candidate_list['R_MainOffset'][i])
            DesignVars = [D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons, R_MainOffset]


            case = f"22MW_Floater_case_{i}"


            # Rank 0 only: mesh + HAMS (creates PotFile on disk)
            if rank == 0:
                from PotFile_generator.Rhino.Mesh_generator import gen_mesh
                from PotFile_generator.HAMS.HAMS_analysis import run_HAMS
                gdf_abs_path = gen_mesh(input_Dir, DesignVars, case)
                HAMS_env = run_HAMS(HAMS_Dir, input_Dir, gdf_abs_path, case)
                PotFile_Dir = HAMS_env.run_HAMS_case()
                copy_wind_Dir(case)
            else:
                PotFile_Dir = None


            # Share the produced path to all ranks and sync
            PotFile_Dir = bcast(PotFile_Dir)
            barrier()


            # All ranks proceed with WEIS using the shared path
            run_OpenFAST(
            fname_wt_input,
            fname_modeling_options,
            fname_analysis_options,
            DesignVars,
            PotFile_Dir,
            case,
            )


            # Optional: sync between iterations to avoid FS contention
            barrier()