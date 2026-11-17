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

try:
    from . import common
except ImportError:  # run as a script: python local_src/susch.py
    import common


from pprint import pprint

pp = pprint
plt.rcParams['figure.dpi']  = 300
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size']   = 10
#######################################################################################################################################
# Functions to get and select Athens DAS coordinates
""" Thoughts
    First, I need to get the coordinates of each DAS channel:
    - For each fiber, get a list of longitudes, latitudes, and channel indices, for valid channels.
        - Note: The channel indices from Mohammad's data are 1-based. This should be converted to 0-based indices for latter step in preparing time series hdf5 file.
    - Plot the fiber geometry on a map, with the channel indices labeled. This is for helping selecting/discarding channels.
    - Manually select channels so that they are close to being linear shape.
"""

def get_das_raw_coord_athens(pkl_fnm='wd/711/a/athens_coord_dict.pkl', verbose=False):
    """
    Return a dictionary containing the coordinates of the Athens DAS arrays. The dictionary is saved to a pickle file for future use.
    #
    pkl_fnm: The filename the pickle file to save the dictionary to.
    verbose: If True, print the filenames of the CSV files being read.
    #
    Return:
    coord_dict: A dictionary containing the coordinates of the Athens DAS arrays.
                They keys are tuples of (color, tag), where color is one of 'red', 'green', 'orange', or 'purple', 
                and tag is one of 'before_11June' or 'after_11June'.
                The values are dictionaries containing the following keys:
                'filename': The filename of the CSV file.
                'longitude': A numpy array of the longitudes of the channels.
                'latitude': A numpy array of the latitudes of the channels.
                'ich': A numpy array of the channel numbers. ONE-BASED INDEXING!!!
                'valid_longitude': A numpy array of the longitudes of the valid channels.
                'valid_latitude': A numpy array of the latitudes of the valid channels.
                'valid_ich': A numpy array of the channel numbers of the valid channels. ONE-BASED INDEXING!!!
    """
    coord_dict = {}
    for ifnm, fnm in enumerate(sorted(glob('Athens-coord/data/*/*csv'))):
        color = fnm.split('/')[-1].split('_')[0]
        key = fnm.split('/')[-2]
        #
        df = pd.read_csv(fnm)
        if 'red' in fnm:
            # create a list of True or False depending on whether the value in the column 'is_gap' is True or False
            df['valid'] = ~df['is_gap']
            df['color'] = df['valid'].apply(lambda x: 'red' if x else '#999999')
        else:
            color = 'green'
            if 'orange' in fnm:
                color = 'orange'
            elif 'purple' in fnm:
                color = 'purple'
            # create a list of Yes or Nan depending on whether the value in the column 'position' is NaN or not
            df['valid'] = df['position'].apply(lambda x: False if pd.notna(x) else True)
            df['color'] = df['valid'].apply(lambda x: color if x else '#999999')
        #
        valid_ich       = np.array( [x for x,y in zip(df['channel'].values,   df['valid'].values) if y] )
        valid_longitude = np.array( [x for x,y in zip(df['longitude'].values, df['valid'].values) if y] )
        valid_latitude  = np.array( [x for x,y in zip(df['latitude'].values,  df['valid'].values) if y] )
        #
        coord_dict[(color, key)] = {
            'filename': fnm,
            'all_lon':   np.array(df['longitude'].values),
            'all_lat':   np.array(df['latitude'].values),
            'all_ich':   np.array(df['channel'].values),
            'valid_lon': valid_longitude,
            'valid_lat': valid_latitude,
            'valid_ich': valid_ich  # Note, the index are 1-based!!!
        }
        #
        if verbose:
            print(color, key, fnm)
    with open(pkl_fnm, 'wb') as fid:
        pickle.dump(coord_dict, fid)
    ####
    return coord_dict
def select_das_ch_athens(coord_dict, selection_list=None):
    """
    Select the linear channels from the coordinate dictionary.
    #
    coord_dict:     A dictionary containing the coordinates of the Athens DAS arrays.
    selection_list: A list of tuples, each containing the color, tag, and the range of channel numbers to select.
    #
    Return: a new coord_dict.
    """
    #coord_dict = deepcopy(coord_dict)
    res = {}
    if selection_list is None:
        selection_list = [   ('green',  'before_11June',  1200, 3200),
                            ('green',  'after_11June',   2600, 5800),
                            ('orange', 'before_11June',  1200, 3400),
                            ('orange', 'after_11June',   2800, 5800),
                            ('purple', 'before_11June',     0,  800),
                            ('purple', 'after_11June',    200, 1800),
                            ('red',    'before_11June',     0, 2000),
                            ('red',    'after_11June',      0, 4600) ]
    for color, tag, ichmin, ichmax in selection_list:
        key = (color, tag)
        res[key] = deepcopy(coord_dict[key])
        ich = res[key]['valid_ich']
        lon = res[key]['valid_lon']
        lat = res[key]['valid_lat']
        tmp = np.where( (ich >= ichmin) & (ich <= ichmax) )[0]
        res[key]['selected_ich'] = ich[tmp]
        res[key]['selected_lon'] = lon[tmp]
        res[key]['selected_lat']  = lat[tmp]
        res[key]['selected_ichmin']    = ichmin
        res[key]['selected_ichmax']    = ichmax
    return res
def plot_das_coord_athens(coord_dict, same_ax=False, figname=None):
    """
    Plot the coordinates of the Athens DAS arrays.
    #
    coord_dict: A dictionary containing the coordinates of the Athens DAS arrays.
    same_ax: If True, plot all arrays on the same axis. If False, plot each array on a separate axis.
    #
    Return: (fig, axlst) or (fig, ax) depending on same_ax.
    """
    if same_ax:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), subplot_kw={'projection': ccrs.PlateCarree()} )
        axlst = [ax1, ax2] * len(coord_dict.keys())
    else:
        fig, axmat = plt.subplots(2, 4, figsize=(20, 8), gridspec_kw={'hspace': 0.3, 'wspace': 0.3}, subplot_kw={'projection': ccrs.PlateCarree()} )
        axlst = axmat.T.ravel()
    ###############################################################
    for ax in axlst:
        gl = ax.gridlines( draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
    for ikey, key in enumerate(sorted(coord_dict.keys())):
        color, tag = key
        ax = axlst[ikey]
        #
        v = coord_dict[key]
        #####
        ax.scatter(v['all_lon'],        v['all_lat'],         c='#bbbbbb', s=0.5, zorder=1, transform=ccrs.PlateCarree(), label=tag )
        if 'valid_lon' in v:
            ax.scatter(v['valid_lon'],  v['valid_lat'],   c=color,         s=0.5, zorder=2, transform=ccrs.PlateCarree(), label='Valid' )
        if 'selected_lon' in v:
            ax.scatter(v['selected_lon'], v['selected_lat'],  c='#999999',   s=80,  zorder=0, transform=ccrs.PlateCarree(), label='Selected' )
        #####
        for ich in range(0, len(v['all_ich'])):
            if v['all_ich'][ich] % 200 == 0:
                ax.scatter(v['all_lon'][ich], v['all_lat'][ich], c='k', s=20, zorder=0)
                ax.text(   v['all_lon'][ich], v['all_lat'][ich], str(v['all_ich'][ich]), fontsize=6, zorder=2)
        #
        ax.set_title(v['filename'], fontsize=8, pad=0, y=1.02)
        # remove duplicate labels in the legend
    ###############################################################
    if same_ax:
        for ax in (ax1, ax2):
            ax.set_title('Athens DAS Arrays', fontsize=12, pad=0, y=1.02)
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), fontsize=8, ncol=3)
        if figname is not None:
            plt.savefig(figname, bbox_inches='tight', pad_inches=0.1, dpi=200)
        return fig, (ax1, ax2)
    else:
        for ax in axlst:
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc=(0, -0.3), fontsize=8, ncol=3)
        if figname is not None:
            plt.savefig(figname, bbox_inches='tight', pad_inches=0.1, dpi=200)
        return fig, axlst



#######################################################################################################################################
# Functions to prepare the Athens DAS data
def get_fnm_list_athens(color, date_str):
    """
    Return a pandas DataFrame containing the filenames, start times, end times, and sampling rates of the Athens DAS data files in the specified folder.
    #
    color: The color of the Athens DAS array. One of 'red', 'green', 'orange', or 'purple'.
    date_str: The date string in the format 'YYYYMMDD' to select the files for that date.
    #
    Return:
    df: A pandas DataFrame containing the filenames, start times, end times, and sampling rates of the Athens DAS data files. The DataFrame has the following columns:
        'filename': The filename of the data file.
        'starttime': The start time of the data file as a timezone-aware datetime object in UTC (inclusive).
        'endtime': The end time of the data file as a timezone-aware datetime object in UTC (exclusive).
        'sampling_rate': The sampling rate of the data file in Hz.
    """
    fnms = list()
    start_ts = list()
    end_ts = list() # each file has [starttime, endtime)
    sampling_rates = list()
    ####
    template = f"000_data/swp_das_scratch_Mohammed_202505_Athens_ln/{color}_*/SR_*Hz/{date_str}/"
    tmp = glob(template)
    ####
    for folder_name in tmp:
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
    df = pd.DataFrame({'filename': fnms, 'starttime': start_ts, 'endtime': end_ts, 'sampling_rate': sampling_rates})
    return df
def prepare_data_athens(color, tmin, tmax, wnd_step_sec, wnd_dur_sec, ofolder, verbose=True, event_dict=None, sel_coord_dict=None):
    """
    Prepare the Athens DAS data for analysis.
    #
    color:        The color of the Athens DAS array. One of 'red', 'green', 'orange', or 'purple'.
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
        tmp = get_das_raw_coord_athens(verbose=False)
        sel_coord_dict = select_das_ch_athens(tmp) # in default, select linear parts
    #### step 0
    # check if color is included in the selection list
    clrs = [c for (c, t) in sel_coord_dict.keys()]
    if color not in clrs:
        return list()
    #### step 1
    # get the df, which has the following columns: filename, starttime, endtime, sampling_rate
    date_str = tmin.strftime('%Y%m%d')
    try:
        raw_df = get_fnm_list_athens(color, date_str)
    except Exception as e:
        print(f'Error getting file list for color {color} and date {date_str}: {e}')
        return list()
    #### Loop for individual time windows
    nstep = 0
    ofnm_lst = list()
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
        for df in df_list:
            ####
            if True:
                for it in ('before_11June', 'after_11June'):
                    if it in raw_df['filename'].iloc[0]:
                        tag = it
                        break
                key = (color, tag)
                if key not in sel_coord_dict:
                    continue
            #### step 3
            # read the data from the selected files and merge them into a single 2D array
            mat2d, sampling_rate = common.rd_many_h5_and_merge(df['filename'].tolist(),
                                                               df['sampling_rate'].tolist(),
                                                               data_key='Acquisition/Raw[0]/RawData')
            #### step 4 
            # Select channels
            if True:
                for it in ('before_11June', 'after_11June'):
                    if it in raw_df['filename'].iloc[0]:
                        tag = it
                        break
                key = (color, tag)
                if key not in sel_coord_dict:
                    continue
                #
                lon = sel_coord_dict[key]['selected_lon']
                lat = sel_coord_dict[key]['selected_lat']
                ich = sel_coord_dict[key]['selected_ich']
                #
                metadata_dict = {'color': color, 'tag': tag}
                mat2d = common.select_rcvs(mat2d, ich-1)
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
def plot_data_athens(filename, figname=None, axmap=None, axmat=None, cax=None, freq_band=(0.5, 2.0)):
    """
    Plot the data from an Athens DAS h5 file.
    #
    filename: The filename generated by prepare_data_athens().
    show: If True, show the plot. If False, do not show the plot.
    figname: If not None, save the plot to the specified filename.
    """
    fig, (axmap, cax, axmat) = common.plot_raw_h5(filename, figname=None, axmap=axmap, axmat=axmat, cax=cax, freq_band=freq_band)
    ####
    with h5File(filename, 'r') as fid:
        color = fid.attrs['color']
        tag = fid.attrs['tag']
        key = (color, tag)
    coord = get_das_raw_coord_athens()
    lon = coord[key]['all_lon']
    lat = coord[key]['all_lat']
    axmap.scatter(lon, lat, c='k', s=0.1, zorder=1, label='all')
    if figname is not None:
        plt.savefig(figname, bbox_inches='tight', pad_inches=0.1, dpi=200)
    return fig, (axmap, cax, axmat)
    




    with h5File(filename, 'r') as fid:
        mat = fid['/dat'][:]
        stlo = fid['/hdr/stlo'][:]
        stla = fid['/hdr/stla'][:]
        ichs = fid['/hdr/ichs'][:]
        tref_str = fid.attrs['tref_str']
        tstart   = fid.attrs['tstart']
        dt       = fid.attrs['dt']
        nrcv, npts = mat.shape
        color = fid.attrs['color']
        tag   = fid.attrs['tag']
        #
    fig, (ax0, cax, junk, ax1) = plt.subplots(1, 4, figsize=(16, 6), gridspec_kw={'wspace': 0.2, 'width_ratios': [1, 0.02, 0.02, 1]})
    junk.axis('off')
    if True: # plot fiber shape
        raw_coord_dict = get_das_raw_coord_athens(verbose=False)
        #
        key = (color, tag)
        raw_coord = raw_coord_dict[key]
        #
        im = ax0.scatter(raw_coord['valid_lon'], raw_coord['valid_lat'], c=raw_coord['valid_ich'], cmap='rainbow', s=1, marker='.', zorder=1)
        ax0.scatter(stlo, stla, c='k',  s=50, marker='.', zorder=0)
        plt.colorbar(im, cax=cax, label='channel index')
    if True:
        vmax = np.percentile(np.abs(mat), 99)
        extent = [-0.5*dt, (npts-0.5)*dt, nrcv-0.5, -0.5]
        ax1.imshow(mat, aspect='auto', cmap='seismic', vmin=-vmax, vmax=vmax, extent=extent)
        ax1.set_xlim((0, (npts-1)*dt) )
        ax1.set_ylim((nrcv-1, 0))
    if figname is not None:
        plt.savefig(figname, bbox_inches='tight', pad_inches=0.1, dpi=200)
    if not show:
        plt.close(fig)




if __name__ == '__main__':
    from obspy import UTCDateTime
    #######
    raw_coord_dict = get_das_raw_coord_athens(verbose=True)
    print(raw_coord_dict.keys())
    linear_coord_dict = select_das_ch_athens(raw_coord_dict)
    plot_das_coord_athens(linear_coord_dict, figname='junk.png')
    #######
    ####
    df = get_fnm_list_athens('purple', '20250625')
    print(df)
    #####
    tmin = UTCDateTime('2025-06-26T00:00:00.000').datetime
    tmax = UTCDateTime('2025-06-26T00:00:01.000').datetime
    wnd_step_sec = 60*60
    wnd_dur_sec  = 60*4
    ofolder = 'junk/'
    ofnm_lst = prepare_data_athens('purple', tmin, tmax,  wnd_step_sec, wnd_dur_sec, ofolder, verbose=True, event_dict=None, sel_coord_dict=None)
    #####
    for ofnm in ofnm_lst:
        plot_data_athens(ofnm, figname=ofnm.replace('.h5', '.png'))
