import os, sys
import matplotlib.pyplot as plt
import yaml
import raft
import math
import numpy as np
import pandas as pd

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
        design['platform']['members'][0]['l_fill'] = (H_Draft + H_Freeboard) * 0.25  # Assuming 'l_fill' is a placeholder for the height of the main column

        # Offset Column
        design['platform']['members'][1]['rA'] = [R_MainOffset, 0.0, -H_Draft]
        design['platform']['members'][1]['rB'] = [R_MainOffset, 0.0, H_Freeboard]
        design['platform']['members'][1]['stations'] = [0, H_Freeboard + H_Draft]
        design['platform']['members'][1]['d'] = D_OffsetCol
        design['platform']['members'][1]['l_fill'] = (H_Draft + H_Freeboard) * 0.35  # Assuming 'l_fill' is a placeholder for the height of the offset column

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
        ############# JG 250910 start #############
        constraints = self.get_constraintVal(design, results)
        ############# JG 250910 end #############
        return objectives, constraints

    ############# JG 250903 start #############
    def get_objectiveVal(self, results):
        objectives = [
            results['properties']['shell mass']
        ]
        return objectives

    ############# JG 250910 start #############
    def get_constraintVal(self, design, results):
    ############# JG 250910 end #############
        pitch_peak_idx, pitch_peak_value = max(enumerate(results['case_metrics'][0][0]['pitch_PSD']), key=lambda x: x[1])
        heave_peak_idx, heave_peak_value = max(enumerate(results['case_metrics'][0][0]['heave_PSD']), key=lambda x: x[1])
        ############# JG 250906 start #############
        wave_peak_idx, wave_peak_value = max(enumerate(results['case_metrics'][0][0]['wave_PSD']), key=lambda x: x[1])
        min_freq = design['settings']['min_freq']
        max_freq = design['settings']['max_freq']
        w = np.arange(min_freq, max_freq + 0.5 * min_freq, min_freq) * 2 * np.pi
        constraints = [
                       [max(abs(results['case_metrics'][0][0]['pitch_max']),
                            abs(results['case_metrics'][0][0]['pitch_min']))][0],
                       [max(abs(results['case_metrics'][0][0]['AxRNA_max']),
                            abs(results['case_metrics'][0][0]['AxRNA_min']))][0][0],
                       [results['eigen']['frequencies'][2]][0],
                       [results['eigen']['frequencies'][4]][0],
                       [[heave_peak_value][0] * 2*np.pi, [w[heave_peak_idx]][0] / 2 / np.pi],
                       [[pitch_peak_value][0] * 2*np.pi, [w[pitch_peak_idx]][0] / 2 / np.pi],
                       [[wave_peak_value][0] * 2*np.pi, [w[wave_peak_idx]][0] / 2 / np.pi],
                       [results['properties']['C hydrostatic'][4][4]]
                      ]
        ############# JG 250906 end #############
        return constraints
    ############# JG 250903 end #############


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

    df = pd.read_csv('candidates_solutions.csv')
    df['C_55'] = ""

    for i in range(len(df)):
        D_MainCol = df['D_MainCol'][i]
        D_OffsetCol = df['D_OffsetCol'][i]
        D_Pontoons = df['D_Pontoons'][i]
        H_Freeboard = df['H_Freeboard'][i]
        H_Draft = df['H_Draft'][i]
        H_Pontoons = df['H_Pontoons'][i]
        R_MainOffset = df['R_MainOffset'][i]
        # Run the example with plotting enabled
        FOWT_Eval_env = Eval_FOWT_raft()
        design = FOWT_Eval_env.gen_Design(D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons,
                                          R_MainOffset)
        ############# JG 250902 start #############
        objectiveVar, constraintsVar = FOWT_Eval_env.run_RAFT(design, plot_flag=False)
        df.loc[i, "C_55"] = constraintsVar[7][0]
        df.to_csv('candidate_with_C55.csv', index=False)

    # objectiveVar = [platform_shell_mass]
    # constraintsVar = [
    #   [pitch_max], 0 -> index
    #   [nacelle_acc_max], 1
    #   [Heave Natural Freq.], 2
    #   [Pitch Natural Freq.], 3
    #   [[heave_PSD_peak], [heave_PSD_peak_freq]], 4
    #   [[pitch_PSD_peak], [pitch_PSD_peak_freq]], 5
    #   [[wave_PSD_peak], [wave_PSD_peak_freq]] 6
    # ]
    # print("\nobjectiveVar:")
    # print('platform mass:', objectiveVar[0], '(kg)')
    #
    # print("\nconstraints:")
    # print('pitch_max:', constraintsVar[0], '(deg)')
    # print('nacelle_acc_max:', constraintsVar[1], '(m/s^2)')
    # print('Heave Natural Freq.:', constraintsVar[2], '(Hz)')
    # print('Pitch Natural Freq.:', constraintsVar[3], '(Hz)')
    # print('heave_PSD_peak:', constraintsVar[4][0], '(m^2/Hz)', 'at', constraintsVar[4][1], '(Hz)')
    # print('pitch_PSD_peak:', constraintsVar[5][0], '(deg^2/Hz)', 'at', constraintsVar[5][1], '(Hz)')
    # ############# JG 250906 start #############
    # print('wave_PSD_peak:', constraintsVar[6][0], '(m^2/Hz)', 'at', constraintsVar[6][1], '(Hz)')
    # print('C_55:' , constraintsVar[7], '(N/m)')
    ############# JG 250906 end #############
    ############# JG 250902 end #############
