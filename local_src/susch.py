#!/usr/bin/env python3

from glob import glob
from h5py import File as h5File
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle, os
from cartopy import crs as ccrs
from copy import deepcopy
from sacpy import processing

try:
    from . import common
except ImportError:  # run as a script: python local_src/susch.py
    import common

from pprint import pprint

plt.rcParams['figure.dpi']  = 300
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size']   = 10

#######################################################################################################################################
# Functions to get and select susch DAS coordinates
def get_das_raw_coord_susch():
    """
    Get the raw coordinates of the Susch DAS fiber channels.
    #
    Return:
    coord_dict: a dictionary containing the following keys `2m_10ms` and `10m_5ms`:
                The values are dictionaries containing the following keys:
                - 'stlo': longitude of the stations (float32)
                - 'stla': latitude of the stations (float32)
                - 'stel': elevation of the stations (float32)
                - 'distance_m': distance of the stations (float32)
                - 'ich': channel index of the stations (int32) # note this is 0-based!!!!
    #
    Note: need to enter the `das-susch-coord/` folder and run `run.ipynb` first to
          generate the `susch_ich2lola_2m_10ms.csv` file.
    """
    coord_dict = dict()
    if True: # for 2m_10ms
        coord_dict['2m_10ms'] = dict()
        #####
        ich2lola_csv_fnm = 'das-susch-coord/susch_ich2lola_2m_10ms.csv'
        tmp_df = pd.read_csv(ich2lola_csv_fnm)
        #####
        tmp_dict = {col: tmp_df[col].to_numpy() for col in tmp_df.columns}
        coord_dict['2m_10ms']['all_lon']        = tmp_dict['longitude'].astype(np.float32)
        coord_dict['2m_10ms']['all_lat']        = tmp_dict['latitude' ].astype(np.float32)
        coord_dict['2m_10ms']['all_ele_m']      = tmp_dict['elevation_m'].astype(np.float32)
        coord_dict['2m_10ms']['all_distance_m'] = tmp_dict['distance_m'].astype(np.float32)
        coord_dict['2m_10ms']['all_ich']        = tmp_dict['channel'].astype(np.int32) # note this is 0-based!!!!
    return coord_dict
def select_das_ch_susch(coord_dict, selection_list=None):
    """
    Select the DAS channels of Susch DAS fiber within the given channel index range.
    #
    Args:
    coord_dict: dict, the output of `get_das_raw_coord_susch()
    selection_list: A list of tuples, each containing the tag, ich_min, and ich_max for the selection.
    #
    Return a dict with the same keys as `coord_dict`, but only containing the selected channels
    """
    res = dict()
    if selection_list is None:
        selection_list = [('2m_10ms', 800, 5120-500),
                          ]
    for key, ich_min, ich_max in selection_list:
        res[key] = deepcopy(coord_dict[key])
        # As the channels are 0-based and continuous, we can simply use slicing to select the channels
        res[key]['selected_lon']        = res[key]['all_lon'][ich_min:ich_max]
        res[key]['selected_lat']        = res[key]['all_lat'][ich_min:ich_max]
        res[key]['selected_ele_m']      = res[key]['all_ele_m'][ich_min:ich_max]
        res[key]['selected_distance_m'] = res[key]['all_distance_m'][ich_min:ich_max]
        res[key]['selected_ich']        = res[key]['all_ich'][ich_min:ich_max]
    return res
def plot_das_coord_susch(coord_dict, figname=None):
    """
    Plot the coordinates of the Susch DAS arrays.
    #
    coord_dict: A dictionary containing the coordinates of the Susch DAS arrays.
    #
    Return: (fig, ax)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), subplot_kw={'projection': ccrs.PlateCarree()} )
    ####
    for ax in (ax1, ax2):
        gl = ax.gridlines( draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
    ####
    for ax, key in zip((ax1, ax2), ('2m_10ms', '10m_5ms')):
        ax.set_title(key, y=1.02) # explicit y: cartopy gridliner labels break matplotlib's auto title positioning (y -> inf)
        if key not in coord_dict:
            continue
        v = coord_dict[key]
        ax.scatter(v['all_lon'],        v['all_lat'],         c='k',           s=0.5, zorder=1, transform=ccrs.PlateCarree(), label='all' )
        ax.scatter(v['selected_lon'],   v['selected_lat'],    c='#999999',   s=80,  zorder=0, transform=ccrs.PlateCarree(), label='Selected' )
        ####
        for ich in range(0, len(v['all_ich'])):
            if v['all_ich'][ich] % 200 == 0:
                ax.scatter(v['all_lon'][ich], v['all_lat'][ich], c='k', s=20, zorder=0)
                ax.text(   v['all_lon'][ich], v['all_lat'][ich], str(v['all_ich'][ich]), fontsize=6, zorder=2)
        ####
        ax.legend(loc='lower right', fontsize=8)
    ####
    if figname is not None:
        plt.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.1)
    ####
    return fig, (ax1, ax2)

#######################################################################################################################################
# Functions to prepare the Susch DAS data
def get_fnm_list_susch(date_str):
    """
    Return a pandas DataFrame containing the filenames, start times, end times, and sampling rates of the Athens DAS data files in the specified folder.
    #
    date_str: str, the date string in the format of 'YYYYMMDD'.
    #
    Return:
    df: A pandas DataFrame containing the filenames, start times, end times, and sampling rates of the Athens DAS data files. The DataFrame has the following columns:
            'filename': The filename of the data file.
            'starttime': The start time of the data file as a timezone-aware datetime object in UTC (inclusive).
            'endtime': The end time of the data file as a timezone-aware datetime object in UTC (exclusive).
            'sampling_rate': The sampling rate of the data file in Hz. 
    """
    ####
    fnms = list()
    start_ts = list()
    end_ts = list() # each file has [starttime, endtime)
    sampling_rates = list()
    ####
    folder_temp1 = f'000_data/swp_das_202112_Susch_DATA_ALL/DATA_RAW_OK_10m_5ms/susch_10m_993_p0/{date_str}'
    folder_temp2 = f'000_data/swp_das_202112_Susch_DATA_ALL/DATA_RAW_OK_2m_10ms/Susch_2m_214_p3_SORTED/{date_str}'
    folder_temp3 = f'000_data/swp_das_202112_Susch_DATA_ALL/DATA_RAW_OK_2m_10ms/Susch_2m_510_p2_SORTED/{date_str}'
    folder_temp4 = f'000_data/swp_das_202112_Susch_DATA_ALL/DATA_RAW_OK_2m_10ms/Susch_2m_567_p1_SORTED/{date_str}'
    for temp in (folder_temp1, folder_temp2, folder_temp3, folder_temp4):
        ####
        tmp = glob(temp)
        if len(tmp) <= 0:
            continue
        if len(tmp) > 1:
            print(temp)
            raise ValueError(f"Expected one folder, but found {len(tmp)} folders for date {date_str}")
        folder_name  = tmp[0]
        ####
        csv_fnm = f"{folder_name}/filelist.csv"
        day_df = pd.read_csv(csv_fnm)
        some_fnms = [f'{folder_name}/{it}'                     for it in day_df['name'].tolist() ]
        some_start_ts = [datetime.strptime(it, '%Y%m%d_%H%M%S.%f') for it in day_df['t0'].tolist()] 
        some_dur_sec = day_df['Ns']/day_df['fs']
        some_end_ts = [st + timedelta(seconds=dur) for st, dur in zip(some_start_ts, some_dur_sec)]
        some_fs     = day_df['fs'].tolist()
        ####
        fnms.extend(   some_fnms )
        start_ts.extend(some_start_ts)
        end_ts.extend(  some_end_ts )
        sampling_rates.extend(some_fs)
        ###############################################
        ####
        #sampling_rate = 200 if 'DATA_RAW_OK_10m_5ms' in folder_name else 100
        #####
        #template = f"{folder_name}/*.h5"
        #tmp_fnms = sorted( glob(template) )
        #####
        #for it in tmp_fnms:
        #    try:
        #        with h5File(it, 'r') as fid:
        #            #npts = fid['Acquisition/Raw[0]/RawData'].shape[0]
        #            count = fid['/Acquisition/Raw[0]/RawData'].attrs['Count']
        #            nch = fid['/Acquisition/Raw[0]'].attrs['NumberOfLoci']
        #            npts = int(count/nch)
        #            # get tstart
        #            tmp = it.split('/')[-1] # susch__UTC_20220215_140816.510.h5
        #            tmp = tmp.split('_')
        #            tmp = f'{tmp[3]}T{tmp[4]}'.replace('.h5', '')
        #            tstart = datetime.strptime(tmp, '%Y%m%dT%H%M%S.%f')   # UTC, timezone-aware
        #            # get tend
        #            tend   = tstart + timedelta(seconds=npts / sampling_rate)
        #            ####
        #            fnms.append(it)
        #            start_ts.append(tstart)
        #            end_ts.append(tend)
        #            sampling_rates.append(sampling_rate)
        #    except Exception as e:
        #        print(f"Error reading file {it}: {e}")
        #        continue
        #    pass
    df = pd.DataFrame({'filename': fnms, 'starttime': start_ts, 'endtime': end_ts, 'sampling_rate': sampling_rates})
    return df
def prepare_data_susch(tmin, tmax,  wnd_step_sec, wnd_dur_sec, ofolder, verbose=True, event_dict=None, sel_coord_dict=None):
    """
    Prepare the susch DAS data for analysis.
    #
    tmin:         The minimum time (inclusive).
    tmax:         The maximum time (exclusive). tmax and tmin should be on the same day!!!
    wnd_step_sec: The step size in seconds for the sliding window.
    wnd_dur_sec:  The duration in seconds for the sliding window.
    ofolder:      The name of the output folder to save the prepared data files.
    verbose:      If True, print the filenames of the prepared data files.
    event_dict:   A dictionary containing event information to be added to the metadata of the prepared data files. If None, no event information is added.
    sel_coord_dict:   A dictionary containing coordinate information for the DAS channels. If None, a default coordinate dictionary is used.
    #
    Return: None
    """
    ####
    if sel_coord_dict is None:
        tmp = get_das_raw_coord_susch()
        sel_coord_dict = select_das_ch_susch(tmp) # in default, discard the two ends
    #### step 1
    # get the df, which has the following columns: filename, starttime, endtime, sampling_rate
    date_str = tmin.strftime('%Y%m%d')
    try:
        raw_df = get_fnm_list_susch(date_str)
    except Exception as e:
        print(f'Error getting file list for date {date_str}: {e}')
        return list()
    #### Loop for individual time windows
    nstep = 0
    ofnm_lst = list()
    ####
    while True:
        wnd_start = tmin + timedelta(seconds=wnd_step_sec) * nstep
        if wnd_start >= tmax:
            break
        nstep += 1
        #### step 2
        # select the files that overlap with the current window
        df_list = common.select_fnms(raw_df['filename'].tolist(),
                                     raw_df['starttime'].tolist(),
                                     raw_df['endtime'].tolist(),
                                     raw_df['sampling_rate'].tolist(),
                                     wnd_start, wnd_dur_sec )
        ####
        for df in df_list:
            #### step 3
            #print(df['filename'].tolist())
            # read the data from the selected files and merge them into a single 2D array
            mat2d, sampling_rate = common.rd_many_h5_and_merge(df['filename'].tolist(),
                                                               df['sampling_rate'].tolist(),
                                                               data_key='Acquisition/Raw[0]/RawData')
            #print(mat2d.shape, sampling_rate)
            #### step 4 
            # Select channels
            if True:
                ####
                tag = None
                for it in '2m_10ms', '10m_5ms':
                    if it in df['filename'].iloc[0]:
                        tag = it
                        break
                ####
                lon = sel_coord_dict[tag]['selected_lon']
                lat = sel_coord_dict[tag]['selected_lat']
                ich = sel_coord_dict[tag]['selected_ich']
                #
                metadata_dict = {'tag': tag}
                mat2d = common.select_rcvs(mat2d, ich) # the ich is 0-based!!!
            #### step 5
            # Write out to h5 file
            if True:
                if event_dict is not None:
                    metadata_dict.update(event_dict)
                if os.path.exists(ofolder) is False:
                    os.makedirs(ofolder)
                starttime=df['starttime'].iloc[0]
                endtime  =df['endtime'].iloc[-1]
                starttime_str = starttime.strftime('%Y-%m-%dT%H:%M:%S.%f')
                endtime_str   = endtime.strftime('%Y-%m-%dT%H:%M:%S.%f')
                ofnm = f"{ofolder}/{starttime_str}_{endtime_str}.h5"
                common.wrt_h5(mat2d, lon, lat, ich, tref=starttime, tstart=0.0, dt=1.0/sampling_rate,
                              ofnm=ofnm, metadata_dict=metadata_dict)
                ofnm_lst.append(ofnm)
                if verbose:
                    print(ofnm)
    return ofnm_lst
def plot_data_susch(filename, figname=None, axmap=None, axmat=None, cax=None, freq_band=(0.5, 2.0)):
    """
    Plot the data from an Athens DAS h5 file.
    #
    filename: The filename generated by prepare_data_athens().
    show: If True, show the plot. If False, do not show the plot.
    figname: If not None, save the plot to the specified filename.
    #
    Return: (fig, (axmap, cax, axmat))
    """
    fig, (axmap, cax, axmat) = common.plot_raw_h5(filename, figname=None, axmap=axmap, axmat=axmat, cax=cax, freq_band=freq_band)
    ####
    with h5File(filename, 'r') as fid:
        tag = fid.attrs['tag']
    coord = get_das_raw_coord_susch()
    lon = coord[tag]['all_lon']
    lat = coord[tag]['all_lat']
    axmap.scatter(lon, lat, c='k', s=0.1, zorder=1, label='all')
    if figname is not None:
        plt.savefig(figname, bbox_inches='tight', pad_inches=0.1, dpi=200)
    return fig, (axmap, cax, axmat)



    
if __name__ == "__main__":
    from obspy import UTCDateTime
    ####
    raw_coord = get_das_raw_coord_susch()
    selected_coord = select_das_ch_susch(raw_coord)
    plot_das_coord_susch(selected_coord, figname='junk.png')
    ####
    df = get_fnm_list_susch('20220119')
    #print(df)
    #####
    tmin = UTCDateTime('2022-03-13T00:00:00.000').datetime
    tmax = UTCDateTime('2022-03-13T00:00:01.000').datetime
    wnd_step_sec = 60*60
    wnd_dur_sec  = 60*4
    ofolder = 'junk/'
    ofnm_lst = prepare_data_susch(tmin, tmax,  wnd_step_sec, wnd_dur_sec, ofolder, verbose=True, event_dict=None, sel_coord_dict=None)
    #####
    for ofnm in ofnm_lst:
        plot_data_susch(ofnm, figname=ofnm.replace('.h5', '.png'))
