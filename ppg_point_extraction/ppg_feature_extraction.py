import function
import numpy as np
import pandas as pd
import ppg_point_extraction
import ppg_feature_calculation
import matplotlib.pyplot as plt
from scipy.stats import zscore
import scipy
import os


# Read PPG from RAW_DATA one by one
folder_path = '/Users/ziyiwang/Documents/Project_2026_month1_6/Work_260223_continuous_BP_monitoring/DATA/waveform_data'
all_first_columns = []


# Iterate through all subfolders
for subfolder in sorted(os.listdir(folder_path)):
    subfolder_path = os.path.join(folder_path, subfolder)
    
    if not os.path.isdir(subfolder_path):
        continue
    print(f"Processing: {subfolder}")
    # Get and sort all csv files in the subfolder
    csv_files = sorted([f for f in os.listdir(subfolder_path) if f.endswith('.csv') and not f.startswith('Features_')])
    for idx, csv_file in enumerate(csv_files):
        

        print(f"  Processing: {csv_file}")
        csv_path = os.path.join(subfolder_path, csv_file)
        df = pd.read_csv(csv_path)

        second_column = df.iloc[:, 1].values

        # Flip the second column to make it upright, then detrend the PPG signal using a rolling mean with a window size of 100
        PPG_ird_flipped = np.flip(second_column)
        baseline_ird = function.fast_rolling_mean(PPG_ird_flipped, 100)
        PPG_ird_detrended = PPG_ird_flipped - baseline_ird
        

        # Remove PPG Noise using Butterworth Bandpass Filter
        PPG_ird_detrended = function.butter(PPG_ird_detrended, 100, 0.5, 8, 1)

        # Normalize PPG, VPG, APG Signal to zero mean and unit Standard Derivation
        Normalized_PPG = scipy.stats.zscore( PPG_ird_detrended) 
        first_deri = np.gradient(Normalized_PPG)
        second_deri = np.gradient(first_deri)
        third_deri = np.gradient(second_deri)

        VPG = function.butter(first_deri, 100, 0, 5, 2)
        APG = function.butter(second_deri, 100, 0, 5, 2)
        PPG_third = function.butter(third_deri, 100, 0, 5, 2)

        VPG = zscore(VPG)
        APG = zscore(APG)
        PPG_third = zscore(PPG_third)

        # Detect PPG Peaks using AMPD Algorithm, 
        # Peaks between two adjacent beats are used as inputs in 'ppg_point_extraction' function
        PPG_peaks = function.AMPD(Normalized_PPG)
        len_peaks = len(PPG_peaks)
                

        # Set Sample Time     
        Sample_Time = 0.01                


        # Initialize PPG, VPG, APG feature points and features
        PPG_Loc = np.zeros((len(PPG_peaks)-2, 5))
        VPG_Loc = np.zeros((len(PPG_peaks)-2, 4))
        APG_Loc = np.zeros((len(PPG_peaks)-2, 7))
        PPG_Features = {
            'TimeSpan': np.zeros((len_peaks - 2, 24)),
            'Features of PPG Amplitude': np.zeros((len_peaks - 2, 15)),
            'Features of VPG and APG': np.zeros((len_peaks - 2, 23)),
            'Waveform Area': np.zeros((len_peaks - 2, 9)),
            'Power Area': np.zeros((len_peaks - 2, 15)),
            'Ratio': np.zeros((len_peaks - 2, 33)),
            'Slope': np.zeros((len_peaks - 2, 16)),
            'PPG Widths': np.zeros((len_peaks - 2, 18)),
            'Others': np.zeros((len_peaks - 2, 3)),
            'Total': np.zeros((len_peaks - 2, 156))
        }

        # # Plot PPG, VPG, APG Signal and their feature points
        # plt.figure()
        # plt.plot(Normalized_PPG, linewidth = 2.5, color = 'black', zorder=1)
        # plt.plot(VPG, linewidth = 2.5, color = 'blue')
        # plt.plot(APG, linewidth = 2.5, color = 'orange')
        # plt.show() 


        # Extract Feature points and calculate features beat by beat
        for beat in range(0, len_peaks - 2):
            try:
                # print(f"Processing beat {beat}")
                _, PPG_Loc, VPG_Loc, APG_Loc = ppg_point_extraction.ppg_point_extraction(0, PPG_peaks[beat], PPG_peaks[beat+1], PPG_peaks[beat+2], \
                                beat, Sample_Time, Normalized_PPG, VPG, APG, PPG_third, PPG_Loc, VPG_Loc, APG_Loc)


                PPG_Features = ppg_feature_calculation.ppg_feature_calculation(0, Sample_Time, beat, \
                                PPG_Loc, VPG_Loc, APG_Loc, Normalized_PPG, VPG, APG, PPG_Features)


            
            except Exception as e:
                print(f"    Feature extraction {csv_file} error: {e}")


        file_name = os.path.basename(csv_file)
        parts = file_name.replace('.csv', '').split('_')
        if len(parts) >= 5:
            SBP = parts[-3]
            DBP = parts[-2]
            HR = parts[-1]
        else:
            SBP = ''
            DBP = ''
            HR = ''

        # Create a DataFrame containing PPG_Features['Total']
        feature_columns = [str(i) for i in range(1, 157)]
        df = pd.DataFrame(PPG_Features['Total'], columns=feature_columns)

        # Insert SBP, DBP, and HR columns at the beginning
        df.insert(0, 'SBP', SBP)
        df.insert(1, 'DBP', DBP)
        df.insert(2, 'HR', HR)

        # Generate output file name
        base_name = os.path.splitext(os.path.basename(csv_file))[0]
        output_dir = os.path.join('.', 'OUTPUT', subfolder)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        csv_file_path = os.path.join(output_dir, f'Features_{base_name}.csv')

        # Save file
        df.to_csv(csv_file_path, index=False)




        


