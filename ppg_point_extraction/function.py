######################################################
##               Definition of Functions
## Definition of Functions used when extracting points and features
######################################################

import numpy as np
from scipy import signal,stats
from sklearn import preprocessing


def butter(data_list, Fs, min_, max_, filter_type):
    if filter_type == 1:

        w1 = 2 * min_ / Fs
        w2 = 2 * max_ / Fs
        b, a = signal.butter(2, [w1, w2], btype='bandpass', output='ba')
    elif filter_type == 2:
        
        w = 2 * max_ / Fs
        b, a = signal.butter(2, w, btype='low', output='ba')
    else:
        raise ValueError("filter_type only 1 or 2")

    filteredData = signal.filtfilt(b, a, data_list)
    return filteredData


def filterbandpass(raw_data, order, sample_fre, fl, fh):
    Fn = sample_fre/2
    b, a = butter(order, [fl/Fn, fh/Fn], 'bandpass')
    A, B, C, D = signal.ss2sos(b, a)
    filter_SOS = np.column_stack((A, B, C, D))
    g = np.ones(order + 1)
    filter_data = signal.filtfilt(filter_SOS, g, raw_data)
    return filter_data

def diff_cf(data):
    data_diff=[0 for index in range(len(data)-1)]
    for i in range(0, len(data)-1):
        data_diff[i] = data[i+1]-data[i]
    return data_diff


def MAD(data, yu):
    mean_data = np.median(data)
    data1 = [data[i]-mean_data for i in range(0, len(data))]
    data1 = [abs(data1[i]) for i in range(0, len(data1))]
    mad_data = np.median(data1)
    threshold_h = mean_data + yu * mad_data
    threshold_l = mean_data - yu * mad_data
    for i in range(0, len(data)):
        if (data[i] > threshold_h) or (data[i] < threshold_l):
            data[i] = 0
    return data


def integral(data):
    data_integral = [0 for index in range(len(data) + 1)]
    data_integral[0] = 0
    for i in range(0, len(data)):
        data_integral[i+1] = data_integral[i] + data[i]
    return data_integral

def fast_rolling_mean(arr, window):
    return np.convolve(arr, np.ones(window)/window, mode='same')


def AMPD(data):
    # Detect the peaks of PPG signal
    # return: List of indexs of peaks of input signal

    p_data = np.zeros_like(data, dtype=np.int32)
    count = data.shape[0]
    count1 = count
    arr_rowsum = []
    for k in range(1, count1 // 2 + 1):
        row_sum = 0
        for i in range(k, count1 - k):
            if data[i] > data[i - k] and data[i] > data[i + k]:
                row_sum -= 1
        arr_rowsum.append(row_sum)
    min_index = np.argmin(arr_rowsum)
    max_window_length = min_index
    for k in range(1, max_window_length + 1):
        for i in range(k, count - k):
            if data[i] > data[i - k] and data[i] > data[i + k]:
                p_data[i] += 1
    return np.where(p_data == max_window_length)[0]


def remove_baseline(signal, window_size):
    # signal: input signal
    # window_size: length of moving window
    
    corrected_signal = np.zeros_like(signal)
    weight = np.ones(window_size) / float(window_size)
    baseline = np.mean(signal)
    
    for i in range(0, len(signal), window_size):
        window_start = i
        window_end = min(i + window_size, len(signal))
        mean_within_window = np.mean(signal[window_start:window_end])
        corrected_signal[window_start:window_end] = signal[window_start:window_end] - mean_within_window + baseline

    return corrected_signal


def textWriting(txtName):
    with open('./txtName.txt', 'w') as f:
        for i in range (len(txtName)):
            f.write(str(txtName[i])+'\n')


def datapreprocessing(data):
    dataFiltered = butter(data, 200, 0.5, 8)
    dataStandardization = preprocessing.scale(dataFiltered)
    return dataStandardization

def datamapminmax(raw_data,min,max):
    scaler = preprocessing.MinMaxScaler(feature_range=(min, max))
    data = scaler.fit_transform(raw_data.reshape(-1, 1)).reshape(-1, )
    return data

def datafiltfilt(raw_data):
    b, a = signal.butter(2, 10/100, 'low')
    data = signal.filtfilt(b, a, raw_data)
    data = stats.zscore(data)
    return data

def findmax(num_point, num_start, num_end, data):
    temp = data[num_start]
    for i in range(num_start, num_end):
        if temp <= data[i]:
            temp = data[i]
            num_point = i

    return num_point

def findmin(num_point, num_start, num_end, data):
    temp = data[num_start]
    for i in range(num_start, num_end):
        if temp >= data[i]:
            temp = data[i]
            num_point = i

    return num_point

def finddownzero(num_point, num_start, num_end, data):
    num_down = num_start
    for j in range(num_start, num_end+1):
        if data[j] > 0:
            num_down = j
            break

    for i in range(num_down, num_end+1):
        if data[i]*data[i+1] < 0:
            num_point = i
            break

    return num_point

def findupzero(num_point, num_start, num_end, data):
    num_up = num_start
    for j in range(num_start, num_end+1):
        if data[j] < 0:
            num_up = j
            break

    for i in range(num_up, num_end+1):
        if data[i]*data[i+1] < 0:
            num_point = i
            break

    return num_point

def find_max_peak(num_point, num_start, num_end, data):
    
    max_points = []
    
    for i in range(num_start, num_end):
        if data[i] > data[i - 1] and data[i] > data[i + 1]:
            max_points.append((i, data[i]))

    max_points = max(max_points, key=lambda x: x[1])

    num_point = max_points[0]

    return num_point

def area_calculate(base, num_start, num_end, data):
    
    area_sum = data[num_start] - base
    for i in range(num_start, num_end + 1):
        area_sum += data[i] - base

    if num_end - num_start + 1 <= 0:
        area_sum = np.nan
    else:
        area_sum = area_sum

    return area_sum

def power_area_calculate(base, num_start, num_end, data):

    area_sum = (data[num_start] - base) ** 2
    for i in range(num_start, num_end + 1):
        area_sum += (data[i] - base) ** 2

    if num_end - num_start + 1 <= 0:
        power_area = np.nan
    else:
        power_area = area_sum / (num_end - num_start + 1)

    return power_area

def ppg_derivative(raw_data):

    derivative_data = np.zeros_like(raw_data)

    derivative_data[0] = raw_data[1] - raw_data[0]

    for n in range(1, len(raw_data)):
        derivative_data[n] = raw_data[n] - raw_data[n - 1]
    return derivative_data

def find_closest_min(num_point, num_start, num_end, data):
    
    for i in range(num_start + 1, num_end - 1):
        if data[i] < data[i + 1]:
            num_point = i
            return num_point
        
    return num_point

def find_closest_left_max(num_point, num_start, num_end, data):

    for i in range(num_start - 1, num_end, -1):
        if data[i] > data[i - 1]:
            num_point = i
            return num_point
            
    return num_point

def find_first_right_max(num_point, num_start, num_end, data):
        
    for i in range(num_start + 1, num_end - 1):
        if data[i] > data[i - 1] and data[i] >= data[i + 1]:
            num_point = i
            return num_point
            
    return num_point


def calculate_widths(ppg, num_O, num_S, num_O_next, threshold_sys, threshold_dia):

    sys_threshold_actual = ppg[num_O] + threshold_sys
    dia_threshold_actual = ppg[num_O_next] + threshold_dia

    systolic_start = np.argmax(ppg[num_O:num_S] > sys_threshold_actual) + num_O
    diastolic_end = np.argmax(ppg[num_S:num_O_next] < dia_threshold_actual) + num_S

    systolic_width = num_S - systolic_start
    diastolic_width = diastolic_end - num_S

    return systolic_width, diastolic_width