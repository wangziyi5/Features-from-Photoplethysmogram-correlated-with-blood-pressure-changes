############################################
##        ppg_feature_calculation
## Defination and Calculation of PPG Features
############################################

## Input:
## error_code----Calculate PPG feature points or not.(0:YES, None_Zero:NO)
## sample_time----The sample time of PPG signal
## PPG_Loc----The location of PPG feature points
## VPG_Loc----The location of VPG feature points
## APG_Loc----The location of APG feature points
## ppg----PPG waveform, should be preprocessed and normalized
## vpg----VPG waveform, should be preprocessed and normalized
## apg----APG waveform, should be preprocessed and normalized

## Output:
## error_code----Updated error code for calculation.(0:YES, 1:NO)
## PPG_features----A Structure of PPG features
## NOTES: If there is an error when extracting any features (e.g. inf, NaN), all set to NaN
## If 'N' Point of PPG not significant, extraction may cause error

import function
import numpy as np
from scipy.stats import skew, kurtosis

def ppg_feature_calculation(error_code, sample_time, beat, PPG_Loc, VPG_Loc, APG_Loc, ppg, vpg, apg, PPG_Features):


    num_O = int( PPG_Loc[beat, 0] )
    num_S = int( PPG_Loc[beat, 1] )
    num_N = int( PPG_Loc[beat, 2] )
    num_D = int( PPG_Loc[beat, 3] )
    num_O_next = int( PPG_Loc[beat, 4] )

    num_w = int( VPG_Loc[beat, 0] )
    num_y = int( VPG_Loc[beat, 1] )
    num_z = int( VPG_Loc[beat, 2] )
    num_w_next = int( VPG_Loc[beat, 3] )

    num_a = int( APG_Loc[beat, 0] )
    num_b = int( APG_Loc[beat, 1] )
    num_c = int( APG_Loc[beat, 2] )
    num_d = int( APG_Loc[beat, 3] )
    num_e = int( APG_Loc[beat, 4] )
    num_a2 = int( APG_Loc[beat, 5] )
    num_b2 = int( APG_Loc[beat, 6] )



    if error_code == 0:

        # PPG Feature Type 1: Time Span  Total: 24
        Tm_Oa = (num_a - num_O) * sample_time
        Tm_Ow = (num_w - num_O) * sample_time                                  
        Tm_Ob = (num_b - num_O) * sample_time                                    
        Tm_OS = (num_S - num_O) * sample_time                                   
        Tm_Oc = (num_c - num_O) * sample_time                                     
        Tm_Oy = (num_y - num_O) * sample_time                                     
        Tm_ON = (num_N - num_O) * sample_time                                     
        Tm_OD = (num_D - num_O) * sample_time                                     
        Tss = (num_w_next - num_w) * sample_time                                  
        Tm_Sc = (num_c - num_S) * sample_time                                       
        Tm_Sd = (num_d - num_S) * sample_time                                       
        Tm_Se = (num_e - num_S) * sample_time                                       
        Tm_SD = (num_D - num_S) * sample_time                                    
        Tm_ND = (num_D - num_N) * sample_time                                     
        Tm_bb2 = (num_b2 - num_b) * sample_time                                   
        Tm_bc = (num_c - num_b) * sample_time                                       
        Tm_bd = (num_d - num_b) * sample_time                                       
        Tm_wb = (num_b - num_w) * sample_time                                       
        Tm_wS = (num_S - num_w) * sample_time                                       
        Tm_wc = (num_c - num_w) * sample_time                                                        
        Tm_wd = (num_d - num_w) * sample_time                                       
        Tm_wz = (num_z - num_w) * sample_time                                    
        Tm_ac = (num_c -num_a) * sample_time
        Tm_SO2 = (num_O_next - num_S) * sample_time                                      


        PPG_Features['TimeSpan'][beat, 0:24] = np.array([
            Tm_Oa,
            Tm_Ow,
            Tm_Ob,
            Tm_OS,
            Tm_Oc,
            Tm_Oy,
            Tm_ON,
            Tm_OD,
            Tss,
            Tm_Sc,
            Tm_Sd,                                       
            Tm_Se,                                       
            Tm_SD,                                    
            Tm_ND,                                     
            Tm_bb2,                                   
            Tm_bc,                                       
            Tm_bd,                                     
            Tm_wb,                                     
            Tm_wS,                                     
            Tm_wc,                                                      
            Tm_wd,                                     
            Tm_wz,                                 
            Tm_ac,
            Tm_SO2
        ])


        # PPG Feature Type 2: Features of PPG Amplitude     Total: 15
        AMS = ppg[num_S] - ppg[num_O]
        Am_Oa = ppg[num_a] - ppg[num_O]
        Am_Ow = ppg[num_w] - ppg[num_O]
        Am_Ob = ppg[num_b] - ppg[num_O]
        Am_Oc = ppg[num_c] - ppg[num_O]
        Am_Oy = ppg[num_y] - ppg[num_O]
        Am_OO2 = ppg[num_O_next] - ppg[num_O]
        Am_OD = ppg[num_D] - ppg[num_O]
        Am_ON = ppg[num_N] - ppg[num_O]
        Am_NS = ppg[num_S] - ppg[num_N]
        DID = AMS - Am_OO2
        Am_DS = ppg[num_S] - ppg[num_D]


        PPG_Features['Features of PPG Amplitude'][beat, 0:15] = np.array([
            AMS,
            Am_Oa,
            Am_Ow,
            Am_Ob,
            Am_Oc,
            Am_Oy,
            Am_OO2,
            Am_OD,
            Am_ON,
            Am_NS,
            DID,
            Am_ON/AMS,
            Am_OD/AMS,
            Am_NS/AMS,
            Am_DS/AMS,
        ])


        # PPG Feature Type 3: Features of VPG and APG    Total: 23
        a = apg[num_a]
        b = apg[num_b]
        c = apg[num_c]
        d = apg[num_d]
        e = apg[num_e]


        PPG_Features['Features of VPG and APG'][beat, 0:23] = np.array([
            vpg[num_w],
            vpg[num_y],
            vpg[num_z],
            apg[num_a],
            apg[num_b],
            apg[num_c],
            apg[num_d],
            apg[num_e],
            vpg[num_c],
            vpg[num_d],
            vpg[num_z]/vpg[num_w],
            vpg[num_y]/vpg[num_w],
            vpg[num_c]/vpg[num_w],
            vpg[num_d]/vpg[num_w],
            b/a,                       # No. 54
            c/a,
            d/a,                       # No. 56
            e/a,
            (b - c - d - e)/a,
            (b - c - d)/a,
            (b - d - e)/a,
            (b - e)/a,
            (c + d - b)/a
        ])


        # PPG Feature Type 4: Waveform Area    Total: 9
        S_OO = function.area_calculate(ppg[num_O], num_O, num_O_next, ppg)
        S_OS = function.area_calculate(ppg[num_O], num_O, num_S, ppg)
        S_Oc = function.area_calculate(ppg[num_O], num_O, num_c, ppg)
        S_ON = function.area_calculate(ppg[num_O], num_O, num_N, ppg)
        S_OD = function.area_calculate(ppg[num_O], num_O, num_D, ppg)
        S_SN = function.area_calculate(ppg[num_O], num_S, num_N, ppg)
        S_SD = function.area_calculate(ppg[num_O], num_S, num_D, ppg)
        S_SO2 = S_OO - S_OS
        S_NO2 = function.area_calculate(ppg[num_O], num_N, num_O_next, ppg)
        

        PPG_Features['Waveform Area'][beat, 0:9] = np.array([
            S_OO,
            S_OS,
            S_Oc,
            S_ON,
            S_OD,
            S_SN,
            S_SD,
            S_SO2,
            S_NO2,  
        ])

        # PPG Feature Type 5: Power Area      Total: 15
        power_OS_ppg = function.power_area_calculate(ppg[num_O],num_O,num_S,ppg)
        power_wS_ppg = function.power_area_calculate(ppg[num_O],num_w,num_S,ppg)
        power_Sc_ppg = function.power_area_calculate(ppg[num_O],num_S,num_c,ppg)
        power_Sd_ppg = function.power_area_calculate(ppg[num_O],num_S,num_d,ppg)
        power_OS_vpg = function.power_area_calculate(0,num_O,num_S,vpg)
        power_wS_vpg = function.power_area_calculate(0,num_w,num_S,vpg)
        power_Sc_vpg = function.power_area_calculate(0,num_S,num_c,vpg)
        power_Sd_vpg = function.power_area_calculate(0,num_S,num_d,vpg)
        power_OS_apg = function.power_area_calculate(0,num_O,num_S,apg)
        power_wS_apg = function.power_area_calculate(0,num_w,num_S,apg)
        power_Sc_apg = function.power_area_calculate(0,num_S,num_c,apg)
        power_Sd_apg = function.power_area_calculate(0,num_S,num_d,apg)
        power_OO_ppg = function.power_area_calculate(ppg[num_O],num_O,num_O_next,ppg)
        power_OO_vpg = function.power_area_calculate(0,num_O,num_O_next,vpg)
        power_OO_apg = function.power_area_calculate(0,num_O,num_O_next,apg)
        

        PPG_Features['Power Area'][beat, 0:15] = np.array([
            power_OS_ppg,
            power_wS_ppg,
            power_Sc_ppg,
            power_Sd_ppg,
            power_OS_vpg,
            power_wS_vpg,
            power_Sc_vpg,
            power_Sd_vpg,
            power_OS_apg,
            power_wS_apg,
            power_Sc_apg,
            power_Sd_apg,
            power_OO_ppg,
            power_OO_vpg,
            power_OO_apg,
        ])

        # PPG Feature Type 6: Ratio    Total: 33
        PPG_Features['Ratio'][beat, 0:33] = np.array([
            Tm_Oa / Tss,
            Tm_Ow / Tss,
            Tm_Ob / Tss,
            Tm_OS / Tss,
            Tm_Oc / Tss,
            Tm_Oy / Tss,
            Tm_ON / Tss,
            Tm_wz / Tss,
            Tm_SD / Tss,
            Tm_bb2 / Tss,
            Am_Oa / AMS,
            Am_Ow / AMS,
            Am_Ob / AMS,
            Am_Oc / AMS,
            Am_Oy / AMS,
            Am_OO2 / AMS,
            S_NO2/S_ON,
            ppg[num_S]/ppg[num_O],
            S_OS/S_OO,
            S_Oc/S_OO,
            S_ON/S_OO,
            power_OS_ppg/power_OO_ppg,
            power_wS_ppg/power_OO_ppg,
            power_Sc_ppg/power_OO_ppg,
            power_Sd_ppg/power_OO_ppg,
            power_OS_vpg/power_OO_vpg,
            power_wS_vpg/power_OO_vpg,
            power_Sc_vpg/power_OO_vpg,
            power_Sd_vpg/power_OO_vpg,
            power_OS_apg/power_OO_apg,
            power_wS_apg/power_OO_apg,
            power_Sc_apg/power_OO_apg,
            power_Sd_apg/power_OO_apg,
        ])

        # PPG Feature Type 7: Slope    Total: 16
        m_Sc_ppg = (ppg[num_c] - ppg[num_S])/((num_c - num_S)*sample_time)
        m_Sd_ppg = (ppg[num_d] - ppg[num_S])/((num_d - num_S)*sample_time)
        if num_S != num_b and not np.isnan(apg[num_S]) and not np.isnan(apg[num_b]):
            m_bS_ppg = (ppg[num_S] - ppg[num_b])/((num_S - num_b)*sample_time)
        else:
            m_bS_ppg = np.nan
        m_bc_ppg = (ppg[num_c] - ppg[num_b])/((num_c - num_b)*sample_time)
        m_bd_ppg = (ppg[num_d] - ppg[num_b])/((num_d - num_b)*sample_time)
        m_wS_ppg = (ppg[num_S] - ppg[num_w])/((num_S - num_w)*sample_time)
        m_OS_ppg = (ppg[num_S] - ppg[num_O])/((num_S - num_O)*sample_time)
        m_ab_ppg = (ppg[num_b] - ppg[num_a])/((num_b - num_a)*sample_time)
        m_ab_apg = (apg[num_b] - apg[num_a])/((num_b - num_a)*sample_time)
        if num_S != num_b and not np.isnan(apg[num_S]) and not np.isnan(apg[num_b]):
            m_bS_apg = (apg[num_S] - apg[num_b])/((num_S - num_b)*sample_time)
        else:
            m_bS_apg = np.nan
        m_bc_apg = (apg[num_c] - apg[num_b])/((num_c - num_b)*sample_time)
        m_bd_apg = (apg[num_d] - apg[num_b])/((num_d - num_b)*sample_time)
        m_be_apg = (apg[num_e] - apg[num_b])/((num_e - num_b)*sample_time)
        m_Sc_apg = (apg[num_c] - apg[num_S])/((num_c - num_S)*sample_time)
        m_wS_apg = (apg[num_S] - apg[num_w])/((num_S - num_w)*sample_time)
        m_OS_apg = (apg[num_S] - apg[num_O])/((num_S - num_O)*sample_time)


        PPG_Features['Slope'][beat, 0:16] = np.array([
            m_Sc_ppg,
            m_Sd_ppg,
            m_bS_ppg,
            m_bc_ppg,
            m_bd_ppg,
            m_wS_ppg,
            m_OS_ppg,
            m_ab_ppg,
            m_ab_apg,
            m_bS_apg,
            m_bc_apg,
            m_bd_apg,
            m_be_apg,
            m_Sc_apg,
            m_wS_apg,
            m_OS_apg
        ])
        
        # PPG Feature Type 8: PPG_Widths    Total: 18
        SW10, DW10 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.1*AMS, 0.1*(AMS-Am_OO2))
        SW20, DW20 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.2*AMS, 0.2*(AMS-Am_OO2))
        SW30, DW30 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.3*AMS, 0.3*(AMS-Am_OO2))
        SW40, DW40 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.4*AMS, 0.4*(AMS-Am_OO2))
        SW50, DW50 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.5*AMS, 0.5*(AMS-Am_OO2))
        SW60, DW60 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.6*AMS, 0.6*(AMS-Am_OO2))
        SW70, DW70 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.7*AMS, 0.7*(AMS-Am_OO2))
        SW80, DW80 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.8*AMS, 0.8*(AMS-Am_OO2))
        SW90, DW90 = function.calculate_widths(ppg, num_O, num_S, num_O_next, 0.9*AMS, 0.9*(AMS-Am_OO2))
         

        PPG_Features['PPG Widths'][beat, 0:18] = np.array([
            SW10*sample_time,
            SW20*sample_time,
            SW30*sample_time,
            SW40*sample_time,
            SW50*sample_time,
            SW60*sample_time,
            SW70*sample_time,
            SW80*sample_time,
            SW90*sample_time,
            DW10*sample_time,
            DW20*sample_time,
            DW30*sample_time,
            DW40*sample_time,
            DW50*sample_time,
            DW60*sample_time,
            DW70*sample_time,
            DW80*sample_time,
            DW90*sample_time,
        ])

        # PPG Feature Type 9: Others  Total: 3
        current_beat_raw = ppg[num_O:num_O_next]
        sig_norm = (current_beat_raw - np.min(current_beat_raw)) / (np.max(current_beat_raw) - np.min(current_beat_raw) + 1e-8)

        beat_ac = np.max(sig_norm) - np.min(sig_norm)
        beat_dc = np.mean(np.abs(sig_norm))
        PI = beat_ac / (beat_dc + 1e-8)
        Skewness = skew(sig_norm)
        Kurtosis = kurtosis(sig_norm)
        
        PPG_Features['Others'][beat, 0:3] = np.array([
            PI,
            Skewness,
            Kurtosis
        ])
        





        # Concatenate All Feature Types
        for key in PPG_Features:
            PPG_Features[key] = np.array(PPG_Features[key])


        column_counts = [24, 15, 23, 9, 15, 33, 16, 18, 3]
        start_index = 0

        for key, count in zip(['TimeSpan', 'Features of PPG Amplitude', 'Features of VPG and APG', 'Waveform Area', 'Power Area', 'Ratio', 'Slope',\
                               'PPG Widths', 'Others'], column_counts):
            end_index = start_index + count
            PPG_Features['Total'][beat, start_index:end_index] = PPG_Features[key][beat, :count]
            start_index = end_index
        




    return PPG_Features
