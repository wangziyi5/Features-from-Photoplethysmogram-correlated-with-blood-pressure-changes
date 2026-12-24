############################################
##        ppg_point_extraction
## Identify and extract the feature points from PPG, VPG and APG
############################################

############################################
## Input:
## error_code----Extracted PPG feature points or not.(0:YES, nonZero:NO)
## sample_time----The sample time of PPG signal
## num_onset----Onset of two adjacent heartbeat cycles
## num_mid----Middle peak of two adjacent heartbeat cycles
## num_offset----Offset of two adjacent heartbeat cycles
## ppg----PPG waveform, shoud be a preprocessed and normalized signal
## vpg----VPG waveform, should be preprocessed and normalized
## apg----APG waveform, should be preprocessed and normalized
## third_block----Third derivative of PPG waveform, be preprocessed and normalized

## Output:
## error_code----Updated error code for calculation.(0:YES, 1:NO)
## PPG_Loc----The location of PPG feature points----【O】【S】【N】【D】【O_next】
## VPG_Loc----The location of VPG feature points----【w】【y】【z】【w_next】
## APG_Loc----The location of APG feature points----【a】【b】【c】【d】【e】【a_next】【b_next】


import function
import numpy as np
import math
from scipy.signal import find_peaks


def ppg_point_extraction(error_code,  num_onset, num_mid, num_offset, beat, \
                sample_time, ppg_block, vpg_block, apg_block, third_block, PPG_Loc, VPG_Loc, APG_Loc):

    max_num = num_offset - 1
    min_edge_num = num_onset + 1
    
    num_O = 1
    num_S = 2
    num_N = 3
    num_D = 4
    num_O_next = 5

    num_w = 6
    num_y = 7
    num_z = 8
    num_w_next = 9

    num_a = 10
    num_b = 11
    num_c = 12
    num_d = 13
    num_e = 14
    num_a_next = 15
    num_b_next = 16



    # 【STEP 1---num_a: error code = 21】find the first peak of the two wave: num_a
    if error_code == 0:
        num_a = function.findmax(0, math.floor((num_onset + num_mid) / 2), num_mid, apg_block)
    
    if error_code == 0:
        if  apg_block[num_a - 1] >= apg_block[num_a] or \
            apg_block[num_a + 1] >= apg_block[num_a]:

            peaks, _ = find_peaks(apg_block[math.floor((num_onset + num_mid) / 2):num_mid])
            peaks = peaks + math.floor((num_onset + num_mid) / 2)
            num_a = peaks[0]

    # 【STEP 2---num_w: error code = 11】
    if error_code == 0:
        num_w = function.finddownzero(num_w, num_a, max_num, apg_block)

    # 【STEP 3---num_S: error code = 2】S point
    if error_code == 0:
        num_S = function.finddownzero(num_S, num_w, max_num, vpg_block)
        

    # 【STEP 4---num_O: error code = 1】find point O from num_a to 1[from right to left]
    if error_code == 0:
        for i in range(num_w, min_edge_num, -1):
            if vpg_block[i] * vpg_block[i-1] < 0:
                num_O = i
                break

    # 【STEP 5---num_b: error code = 22】
    if error_code == 0:
        num_b = function.findupzero(num_b, num_w, max_num, third_block)

    # 【STEP 6---num_y: error code = 12】
    if error_code == 0:
        num_y = function.find_closest_min(num_y, num_w, num_mid + math.floor((num_offset - num_mid)/2), vpg_block)

    # 【STEP 15---num_b_next: error code = 27】
    if error_code == 0:
        num_b_next = function.findmin(num_b_next, num_y, max_num, apg_block)


    if error_code == 0:
        num_a_next = function.find_closest_left_max(0, num_b_next, num_mid, apg_block)

    # 【STEP 14---O_next: error code = 5】
    if error_code == 0:
        for i in range(num_a_next, min_edge_num, -1):
            if vpg_block[i]*vpg_block[i-1] < 0:
                num_O_next = i
                break

    # 【STEP 7---num_c and num_d: error code = 23】
    if error_code == 0:
        num_c = function.finddownzero(num_c, num_b, max_num, third_block)
        num_d = function.findupzero(num_d, num_c, max_num, third_block)

        peaks, _ = find_peaks(third_block[num_b:num_c])
        peaks = peaks + num_b
        if len(peaks) >= 2:
            num_c = function.findmin(num_c, peaks[0], peaks[1], third_block)
            num_d = math.floor((num_c + peaks[1]) / 2)


    # 【STEP 8---num_e: error code = 25】Find 'e' location from third derivate (zero-crossing point)
    if error_code == 0:
        num_e = function.finddownzero(num_e, num_d, max_num, third_block)

    if error_code == 0:
        if num_c > num_O_next or num_d > num_O_next or num_e > num_O_next or \
           num_c < num_y or num_d < num_y or num_e < num_y:
            
            # Adjust num_e, num_c, num_d
            num_e = function.find_first_right_max(0, num_y, num_O_next, apg_block)
            if num_e is None or num_e == 0:
                if num_y < num_O_next:
                    num_e = np.argmax(apg_block[num_y:num_O_next]) + num_y
                else:
                    
                    num_e = num_y + 8
            num_c = num_y + math.floor((num_e - num_y) / 3)
            num_d = num_c + math.floor((num_e - num_c) / 3)


    # 【STEP 9---num_z: error code = 13】Find 'z' location from APG (zero-crossing point)
    if error_code == 0:
        num_z = function.finddownzero(num_z, num_e, max_num, apg_block)

    if error_code == 0:
        if num_z >= num_O_next:
            num_z = math.floor((num_e + num_O_next) / 2)

    # 【STEP 10---num_N: error code = 3】N point
    if error_code == 0:
        if vpg_block[num_z] > 0:
            num_N = function.findupzero(num_N, num_e, num_z, vpg_block)
        else:
            num_N = math.floor( (num_e + num_z) / 2)

    # 【STEP 11---num_D: error code = 4】Find 'D' location from VPG(zero-crossing point)
    if error_code == 0:
        if vpg_block[num_z] > 0:
            num_D = function.finddownzero(num_D, num_z, max_num, vpg_block)
        else:
            num_D = num_z + abs(num_z - num_N)



    # 【STEP 13---w_next: error code = 14】
    if error_code == 0:
        num_w_next = function.finddownzero(num_w_next, num_a_next, max_num, apg_block)

    





    PPG_Loc[beat, 0] = num_O
    PPG_Loc[beat, 1] = num_S
    PPG_Loc[beat, 2] = num_N
    PPG_Loc[beat, 3] = num_D
    PPG_Loc[beat, 4] = num_O_next

    VPG_Loc[beat, 0] = num_w
    VPG_Loc[beat, 1] = num_y
    VPG_Loc[beat, 2] = num_z
    VPG_Loc[beat, 3] = num_w_next

    APG_Loc[beat, 0] = num_a
    APG_Loc[beat, 1] = num_b
    APG_Loc[beat, 2] = num_c
    APG_Loc[beat, 3] = num_d
    APG_Loc[beat, 4] = num_e
    APG_Loc[beat, 5] = num_a_next
    APG_Loc[beat, 6] = num_b_next


    # Check if Feature Points Extraction Correct or not ?
    PPG_Loc_check = np.logical_not(np.any(PPG_Loc < 0))
    VPG_Loc_check = np.logical_not(np.any(VPG_Loc < 0))
    APG_Loc_check = np.logical_not(np.any(APG_Loc < 0))

    if PPG_Loc_check and VPG_Loc_check and APG_Loc_check and \
        num_O <= num_S <= num_N <= num_D <= num_O_next and \
        num_w <= num_y <= num_z and \
        num_a <= num_b <= num_c <= num_d <= num_e  <= num_a_next and \
        num_a <= num_w <= num_S and \
        0.2 <= (num_O_next - num_O)*sample_time <= 2:
            error_code = 0
    else:
            error_code = 19


    return error_code, PPG_Loc, VPG_Loc, APG_Loc


