import os, sys
import matplotlib.pyplot as plt
import numpy as np
import yaml
import raft
import math

os.chdir(os.path.dirname(os.path.abspath(__file__)))


class Eval_FOWT_raft:
    def __init__(self, Ori_Design='IEA_22MW_Semi.yaml'):
        self.Old_Design = Ori_Design

    def gen_Design(self, D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons, R_MainOffset):
        with open(self.Old_Design) as file:
            design = yaml.load(file, Loader=yaml.FullLoader)

        # Main Column
        design['platform']['members'][0]['rA'][2] = -H_Draft
        design['platform']['members'][0]['rB'][2] = H_Freeboard
        design['platform']['members'][0]['stations'] = [-H_Draft, H_Freeboard]
        design['platform']['members'][0]['d'] = D_MainCol
        design['platform']['members'][0]['l_fill'] = (
                                                             H_Draft + H_Freeboard) * 0.25  # Assuming 'l_fill' is a placeholder for the height of the main column

        # Offset Column
        design['platform']['members'][1]['rA'] = [R_MainOffset, 0.0, -H_Draft]
        design['platform']['members'][1]['rB'] = [R_MainOffset, 0.0, H_Freeboard]
        design['platform']['members'][1]['stations'] = [0, H_Freeboard + H_Draft]
        design['platform']['members'][1]['d'] = D_OffsetCol
        design['platform']['members'][1]['l_fill'] = (
                                                             H_Draft + H_Freeboard) * 0.35  # Assuming 'l_fill' is a placeholder for the height of the offset column

        # Lower Pontoons
        design['platform']['members'][2]['rA'] = [D_MainCol / 2, 0.0, -H_Draft + H_Pontoons]
        design['platform']['members'][2]['rB'] = [R_MainOffset - D_OffsetCol / 2, 0.0, -H_Draft + H_Pontoons]
        # design['platform']['members'][2]['rA'] = [D_MainCol/2, 0.0, (H_Draft + H_Freeboard)*0.2 - H_Draft]    # IEA 22MW designer define -> H_Draft 변수 제외 필요할지도?
        # design['platform']['members'][2]['rA'] = [D_MainCol/2, 0.0, (H_Draft + H_Freeboard)*0.2 - H_Draft]    # IEA 22MW designer define
        design['platform']['members'][2]['stations'] = [0, R_MainOffset - D_OffsetCol / 2 - D_MainCol / 2]
        design['platform']['members'][2]['d'] = D_Pontoons
        design['platform']['members'][2]['l_fill'] = design['platform']['members'][2]['rB'][0] - \
                                                     design['platform']['members'][2]['rA'][0]

        # Upper Pontoons (is not existing in the technical report) ########
        design['platform']['members'][3]['rA'] = [D_MainCol / 2, 0.0, (H_Draft + H_Freeboard) * 0.987 - H_Draft]
        design['platform']['members'][3]['rB'] = [R_MainOffset - D_OffsetCol / 2, 0.0,
                                                  (H_Draft + H_Freeboard) * 0.987 - H_Draft]

        # Mooring systems
        design['mooring']['points'][3]['location'] = [-(R_MainOffset + D_OffsetCol / 2),
                                                      0.0,
                                                      (-H_Draft + H_Freeboard) * 0.1714 - H_Draft]
        design['mooring']['points'][4]['location'] = [(R_MainOffset + D_OffsetCol / 2) * math.cos(math.pi / 3),
                                                      (R_MainOffset + D_OffsetCol / 2) * math.sin(math.pi / 3),
                                                      (-H_Draft + H_Freeboard) * 0.1714 - H_Draft]
        design['mooring']['points'][5]['location'] = [(R_MainOffset + D_OffsetCol / 2) * math.cos(-math.pi / 3),
                                                      (R_MainOffset + D_OffsetCol / 2) * math.sin(-math.pi / 3),
                                                      (-H_Draft + H_Freeboard) * 0.1714 - H_Draft]
        x = float(design['mooring']['points'][0]['location'][0]) - float(design['mooring']['points'][3]['location'][0])
        z = float(design['mooring']['water_depth']) - float(H_Draft)
        design['mooring']['lines'][0]['length'] = 1.06347 * math.sqrt(
            x ** 2 + z ** 2)  # Adjusted length based on the new geometry
        design['mooring']['lines'][1]['length'] = 1.06347 * math.sqrt(
            x ** 2 + z ** 2)  # Adjusted length based on the new geometry
        design['mooring']['lines'][2]['length'] = 1.06347 * math.sqrt(
            x ** 2 + z ** 2)  # Adjusted length based on the new geometry
        return design

    def run_RAFT(self, design, plot_flag=False):
        # open the design YAML file and parse it into a dictionary for passing to raft
        model = raft.Model(design)
        model.analyzeUnloaded()
        model.solveEigen()
        model.analyzeCases(display=1)

        if plot_flag:
            model.plotResponses()  # Plot the power spectral densities from the load cases
            model.plot()  # Visualize the system in its most recently evaluated mean offset position
            plt.show()

        results = model.calcOutputs()
        objectives = self.get_objectiveVal(results)
        return model, results

    def get_objectiveVal(self, results):
        objectives = {
            'platform_shell_mass': results['properties']['shell mass'],  # Updated to match the new design structure,
            'max_nacelle_acceleration': max(abs(results['case_metrics'][0][0]['AxRNA_max']),
                                            abs(results['case_metrics'][0][0]['AxRNA_min']))[0]
        }
        return objectives

def plotResponsesModel(design, results_Init, results_Opt):
    min_freq = design['settings']['min_freq']
    max_freq = design['settings']['max_freq']
    TwoPi = 2.0*np.pi
    w = np.arange(min_freq, max_freq+0.5*min_freq, min_freq) * 2 * np.pi

    nModel = 2
    nplots = 6

    A = np.zeros((nModel, nplots, len(np.transpose(results_Init['case_metrics'][0][0]['surge_PSD']))))

    A[0,0,:] = results_Init['case_metrics'][0][0]['surge_PSD']
    A[0,1,:] = results_Init['case_metrics'][0][0]['heave_PSD']
    A[0,2,:] = results_Init['case_metrics'][0][0]['pitch_PSD']
    A[0,3,:] = results_Init['case_metrics'][0][0]['AxRNA_PSD'][:, 0]
    A[0,4,:] = results_Init['case_metrics'][0][0]['Mbase_PSD'][:, 0]
    A[0,5,:] = results_Init['case_metrics'][0][0]['wave_PSD']

    A[1, 0, :] = results_Opt['case_metrics'][0][0]['surge_PSD']
    A[1, 1, :] = results_Opt['case_metrics'][0][0]['heave_PSD']
    A[1, 2, :] = results_Opt['case_metrics'][0][0]['pitch_PSD']
    A[1, 3, :] = results_Opt['case_metrics'][0][0]['AxRNA_PSD'][:, 0]
    A[1, 4, :] = results_Opt['case_metrics'][0][0]['Mbase_PSD'][:, 0]
    A[1, 5, :] = results_Opt['case_metrics'][0][0]['wave_PSD']

    fig, ax = plt.subplots(6, 1, sharex=True)

    for iModel in range (nModel):
        ax[0].plot(w/TwoPi, TwoPi*A[iModel,0,:])
        ax[1].plot(w/TwoPi, TwoPi*A[iModel,1,:])
        ax[2].plot(w/TwoPi, TwoPi*A[iModel,2,:])
        ax[3].plot(w/TwoPi, TwoPi*A[iModel,3,:])
        ax[4].plot(w/TwoPi, TwoPi*A[iModel,4,:])
        if iModel == 0:
            label = 'Initial model'
        else:
            label = 'Optimized model'
        ax[5].plot(w/TwoPi, TwoPi*A[iModel,5,:], label=label)

    ax[0].set_ylabel('surge \n '+r'(m$^2$/Hz)')
    ax[1].set_ylabel('heave \n '+r'(m$^2$/Hz)')
    ax[2].set_ylabel('pitch \n '+r'(deg$^2$/Hz)')
    ax[3].set_ylabel('nac. acc. \n '+r'(m/s$^2$/Hz)')
    ax[4].set_ylabel('twr. bend. \n '+r'(Nm$^2$/Hz)')
    ax[5].set_ylabel('wave elev.\n '+r'(m$^2$/Hz)')
    ax[-1].set_xlabel('Frequency (Hz)')
    ax[-1].legend()
    fig.suptitle('RAFT power spectral densities')
    plt.show()


if __name__ == "__main__":
    # Create an instance of the Eval_FOWT_raft class with the original design file
    # Initial design parameters
    D_MainCol = 12.0  # Diameter of the main column
    D_OffsetCol = 12.5  # Diameter of the offset column
    D_Pontoons = 10.0  # Diameter of the pontoons
    H_Freeboard = 15.0  # Height of the freeboard
    H_Draft = 25.0  # Height of the draft
    H_Pontoons = 8.0  # Height of the pontoons
    R_MainOffset = 65.0  # Radius of the main offset

    # Run the example with plotting enabled
    FOWT_Eval_env = Eval_FOWT_raft()
    design = FOWT_Eval_env.gen_Design(D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons,
                                      R_MainOffset)

    model_Init, results_Init = FOWT_Eval_env.run_RAFT(design, plot_flag=False)

    # Optimized design parameters
    D_MainCol = 11.4030 # Diameter of the main column
    D_OffsetCol = 14.9418  # Diameter of the offset column
    D_Pontoons = 12.0532  # Diameter of the pontoons
    H_Freeboard = 14.5521  # Height of the freeboard
    H_Draft = 11.7766  # Height of the draft
    H_Pontoons = 9.2652  # Height of the pontoons
    R_MainOffset = 57.3106  # Radius of the main offset

    # Run the example with plotting enabled
    FOWT_Eval_env = Eval_FOWT_raft()
    design_opt = FOWT_Eval_env.gen_Design(D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons,
                                      R_MainOffset)

    model_Opt, results_Opt = FOWT_Eval_env.run_RAFT(design_opt, plot_flag=False)

    plotResponsesModel(design, results_Init, results_Opt)
    fig1, ax1 = model_Init.plot(color='blue')
    model_Opt.plot(ax=ax1, color='orange')
    plt.show()


