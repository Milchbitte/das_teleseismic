#!/usr/bin/env python3
"""
Santorini DAS 零本地占用索引与按时间窗快速读取器 (Santorini DAS Zero-Storage Loader)

功能:
1. 本地维护一个轻量级 SQLite 时间索引 (santorini_index.sqlite)，收录全部 single_OK (40Hz / 2Hz / 0.1Hz / 1/240Hz)
   以及 Epoch 1-5 文件的精确起止时间与远程路径，避免在 SMB 网络盘上遍历数万个文件导致卡死。
2. 查询或读取数据时，若检测到 /Volumes/das 未挂载但 VPN/内网已通，会自动调用 mount_santorini.sh 挂载。
3. 离线状态下也可随时查询文件索引、通道经纬度/高程/光纤距离 (metadata/GEOMETRY_Santorini_latlonele.csv)。
"""

import argparse
import datetime as dt
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union

try:
    import h5py
except ImportError:
    h5py = None
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "santorini_index.sqlite"
MOUNT_SCRIPT = BASE_DIR / "mount_santorini.sh"
GEOMETRY_CSV = BASE_DIR / "metadata" / "GEOMETRY_Santorini_latlonele.csv"
CHANNEL_LATLON_CSV = BASE_DIR / "metadata" / "latlonele.csv"
CHANNEL_XYZ_CSV = BASE_DIR / "metadata" / "xyz.csv"

CSCS_STORE_DIR = Path("/capstor/store/cscs/userlab/lp130/wyh/202110_SANTORINI_DAS")
MAC_REMOTE_40HZ = Path(
    "/Volumes/das/E2_SWP-DAS_movedhere/202110_Santorini/202110_Santorini/202110_Santorini_downsampled_25ms_8m/40Hz"
)
REMOTE_40HZ = CSCS_STORE_DIR if CSCS_STORE_DIR.is_dir() else MAC_REMOTE_40HZ

# 推荐使用的 4 个整理版单精度数据集 (float32, 含 Distance / scaling=7.062069e8)
DATASETS: Dict[str, Dict[str, Any]] = {
    "40Hz": {
        "folder": "epoch4_25ms_8m_single_OK",
        "fs": 40.0,
        "dt_sec": 0.025,
        "nt": 2400,
        "duration_sec": 60.0,
        "dtype": "float32",
        "desc": "Epoch 4 单精度 40 Hz (25 ms, 每文件 1 分钟, 55440 个文件)",
    },
    "2Hz": {
        "folder": "epoch4_500ms_8m_single_OK",
        "fs": 2.0,
        "dt_sec": 0.5,
        "nt": 600,
        "duration_sec": 300.0,
        "dtype": "float32",
        "desc": "Epoch 4 单精度 2 Hz (500 ms, 每文件 5 分钟, 11087 个文件)",
    },
    "0.1Hz": {
        "folder": "epoch4_10sec_8m_single_OK",
        "fs": 0.1,
        "dt_sec": 10.0,
        "nt": 1440,
        "duration_sec": 14400.0,
        "dtype": "float32",
        "desc": "Epoch 4 单精度 0.1 Hz (10 s, 每文件 4 小时, 145 个文件)",
    },
    "240sec": {
        "folder": "epoch4_240sec_8m_single_OK",
        "fs": 1.0 / 240.0,
        "dt_sec": 240.0,
        "nt": 180,
        "duration_sec": 43200.0,
        "dtype": "float32",
        "desc": "Epoch 4 单精度 1/240 Hz (240 s, 每文件 12 小时, 76 个文件)",
    },
}

# 补充 Epoch 1-5 原始双精度目录（仅当需要 11月4日前或 12月13日后的数据时使用）
FLOAT64_EPOCHS = [
    "20211020_epoch1",
    "20211020_epoch2",
    "20211026_epoch3",
    "20211104_epoch4",
    "20211213_epoch5",
]

FNAME_RE = re.compile(r"_(\d{8})_(\d{6}\.\d+)\.h5$")


def parse_start_time(filename: str) -> Optional[dt.datetime]:
    m = FNAME_RE.search(filename)
    if not m:
        return None
    return dt.datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%Y%m%d_%H%M%S.%f")


def ensure_mounted(auto_mount: bool = True) -> bool:
    if REMOTE_40HZ.is_dir():
        return True
    if not auto_mount or not MOUNT_SCRIPT.is_file():
        return False
    res = subprocess.run(["/bin/bash", str(MOUNT_SCRIPT)], capture_output=True, text=True)
    return res.returncode == 0 and REMOTE_40HZ.is_dir()


def build_index(include_float64: bool = True) -> Path:
    if not ensure_mounted():
        raise RuntimeError("远程目录未挂载，请先连接 ETH VPN/内网并运行 mount_santorini.sh")

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS files")
    cur.execute("DROP TABLE IF EXISTS datasets")
    cur.execute(
        """
        CREATE TABLE datasets (
            dataset TEXT PRIMARY KEY,
            fs REAL,
            dt_sec REAL,
            nt INTEGER,
            nch INTEGER,
            duration_sec REAL,
            dtype TEXT,
            file_count INTEGER,
            first_start TEXT,
            last_end TEXT,
            folder_path TEXT,
            description TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE files (
            dataset TEXT,
            start_ts REAL,
            end_ts REAL,
            start_iso TEXT,
            end_iso TEXT,
            rel_path TEXT,
            filename TEXT
        )
        """
    )

    total_indexed = 0
    for ds_key, meta in DATASETS.items():
        folder = REMOTE_40HZ / meta["folder"]
        dur = meta["duration_sec"]
        rows = []
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".h5") or fn.startswith("."):
                continue
            t0 = parse_start_time(fn)
            if t0 is None:
                continue
            ts0 = t0.replace(tzinfo=dt.timezone.utc).timestamp()
            ts1 = ts0 + dur
            t1 = t0 + dt.timedelta(seconds=dur)
            rel_path = f"{meta['folder']}/{fn}"
            rows.append((ds_key, ts0, ts1, t0.isoformat(), t1.isoformat(), rel_path, fn))

        cur.executemany("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        if rows:
            cur.execute(
                "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ds_key,
                    meta["fs"],
                    meta["dt_sec"],
                    meta["nt"],
                    5501,
                    dur,
                    meta["dtype"],
                    len(rows),
                    rows[0][3],
                    rows[-1][4],
                    str(folder),
                    meta["desc"],
                ),
            )
        total_indexed += len(rows)
        print(f"[索引完成] {ds_key:8s}: {len(rows):6d} 个文件 ({rows[0][3]} ~ {rows[-1][4]})")

    if include_float64:
        rows = []
        dur = 60.0
        for ep in FLOAT64_EPOCHS:
            ep_dir = REMOTE_40HZ / ep
            if not ep_dir.is_dir():
                continue
            for day in sorted(os.listdir(ep_dir)):
                day_dir = ep_dir / day
                if day.startswith(".") or not day_dir.is_dir():
                    continue
                for fn in sorted(os.listdir(day_dir)):
                    if not fn.endswith(".h5") or fn.startswith("."):
                        continue
                    t0 = parse_start_time(fn)
                    if t0 is None:
                        continue
                    ts0 = t0.replace(tzinfo=dt.timezone.utc).timestamp()
                    ts1 = ts0 + dur
                    t1 = t0 + dt.timedelta(seconds=dur)
                    rel_path = f"{ep}/{day}/{fn}"
                    rows.append(("40Hz_float64_all", ts0, ts1, t0.isoformat(), t1.isoformat(), rel_path, fn))

        cur.executemany("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        if rows:
            cur.execute(
                "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "40Hz_float64_all",
                    40.0,
                    0.025,
                    2400,
                    5501,
                    60.0,
                    "float64",
                    len(rows),
                    rows[0][3],
                    rows[-1][4],
                    str(REMOTE_40HZ),
                    "Epoch 1-5 原始双精度 40 Hz (2021-10-20 ~ 2021-12-15, 按天存放)",
                ),
            )
        total_indexed += len(rows)
        print(f"[索引完成] 40Hz_float64_all: {len(rows):6d} 个文件 ({rows[0][3]} ~ {rows[-1][4]})")

    cur.execute("CREATE INDEX idx_files_ds_time ON files (dataset, start_ts, end_ts)")
    conn.commit()
    conn.close()
    print(f"索引构建完毕: 共收录 {total_indexed} 个 HDF5 文件 -> {DB_PATH}")
    return DB_PATH


def _parse_time_arg(t: Union[str, dt.datetime]) -> Tuple[dt.datetime, float]:
    if isinstance(t, dt.datetime):
        dt_obj = t.replace(tzinfo=None)
    else:
        s = t.strip().replace("/", "-").replace("T", " ")
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt_obj = dt.datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"无法解析时间格式: {t}")
    ts = dt_obj.replace(tzinfo=dt.timezone.utc).timestamp()
    return dt_obj, ts


def query_files(
    t_start: Union[str, dt.datetime],
    t_end: Union[str, dt.datetime],
    dataset: str = "40Hz",
) -> List[Dict[str, Any]]:
    """在本地 SQLite 索引中毫秒级查询指定 UTC 时间段内的所有 HDF5 文件路径（无需联网）。"""
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"本地索引不存在: {DB_PATH}")
    _, ts0 = _parse_time_arg(t_start)
    _, ts1 = _parse_time_arg(t_end)
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute(
        """
        SELECT filename, start_iso, end_iso, rel_path, start_ts, end_ts
        FROM files
        WHERE dataset = ? AND end_ts > ? AND start_ts < ?
        ORDER BY start_ts ASC
        """,
        (dataset, ts0, ts1),
    )
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "filename": r[0],
            "start_iso": r[1],
            "end_iso": r[2],
            "rel_path": r[3],
            "abs_path": str(REMOTE_40HZ / r[3]),
            "start_ts": r[4],
            "end_ts": r[5],
        }
        for r in rows
    ]


def load_geometry(only_8m_5501: bool = True) -> Dict[str, np.ndarray]:
    """从本地缓存读取通道经纬度、高程和沿光纤距离（离线可用）。"""
    raw = np.genfromtxt(str(GEOMETRY_CSV), delimiter=",", skip_header=1)
    # columns: idx, latitude, longitude, elevation, distance_m
    if only_8m_5501:
        # 8m 通道对应原始 4m 通道的偶数索引前 5501 个点 (94.994m ~ 45016.882m)
        raw = raw[0 : 5501 * 2 : 2]
    return {
        "channel_index": np.arange(raw.shape[0], dtype=np.int32),
        "raw_index_4m": raw[:, 0].astype(np.int32),
        "latitude": raw[:, 1],
        "longitude": raw[:, 2],
        "elevation_m": raw[:, 3],
        "distance_m": raw[:, 4],
    }


def load_waveform_window(
    t_start: Union[str, dt.datetime],
    t_end: Union[str, dt.datetime],
    dataset: str = "40Hz",
    ch_slice: slice = slice(None),
    convert_to_strain_rate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    按 UTC 时间窗口直接从远程 single_OK 数据集加载并拼接波形。

    返回:
      data: shape (nt_window, nch_selected), float32
      times_utc: shape (nt_window,), datetime64[ms]
      distance_m: shape (nch_selected,), float64
      meta: dict (包含 fs, scaling, files_loaded 等)
    """
    matched = query_files(t_start, t_end, dataset=dataset)
    if not matched:
        raise ValueError(f"在数据集 {dataset} 中未找到覆盖 {t_start} ~ {t_end} 的文件")

    if not ensure_mounted(auto_mount=True):
        raise RuntimeError("远程盘 /Volumes/das 未挂载且自动挂载失败，请先连接 ETH VPN 或有线内网。")

    _, req_ts0 = _parse_time_arg(t_start)
    _, req_ts1 = _parse_time_arg(t_end)

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("SELECT fs, dt_sec FROM datasets WHERE dataset = ?", (dataset,))
    fs, dt_sec = cur.fetchone()
    conn.close()

    blocks = []
    time_blocks = []
    distance_m = None
    scaling = 7.06206897e8

    for item in matched:
        fpath = item["abs_path"]
        f_ts0 = item["start_ts"]
        with h5py.File(fpath, "r") as f:
            nt_file = f["Traces"].shape[0]
            if distance_m is None:
                if "Distance" in f:
                    distance_m = f["Distance"][:, 0][ch_slice]
                elif "offset" in f.attrs:
                    distance_m = np.asarray(f.attrs["offset"])[ch_slice]
                else:
                    distance_m = load_geometry(only_8m_5501=True)["distance_m"][ch_slice]
                if "scaling" in f.attrs:
                    scaling = float(np.asarray(f.attrs["scaling"]).ravel()[0])

            t_vec = f_ts0 + np.arange(nt_file) * dt_sec
            mask = (t_vec >= req_ts0 - 1e-6) & (t_vec <= req_ts1 + 1e-6)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            t_slice = slice(int(idx[0]), int(idx[-1]) + 1)
            arr = f["Traces"][t_slice, ch_slice].astype(np.float32, copy=False)
            blocks.append(arr)
            time_blocks.append((t_vec[t_slice] * 1000.0).astype("datetime64[ms]"))

    data = np.vstack(blocks)
    times_utc = np.concatenate(time_blocks)
    if convert_to_strain_rate:
        data = data / np.float32(scaling)

    meta = {
        "dataset": dataset,
        "fs": fs,
        "dt_sec": dt_sec,
        "scaling": scaling,
        "unit": "strain_rate (1/s)" if convert_to_strain_rate else "optical_intensity (raw)",
        "files_loaded": [m["filename"] for m in matched],
    }
    return data, times_utc, distance_m, meta


def print_summary() -> None:
    if not DB_PATH.is_file():
        print("索引尚未生成，请运行: python3 santorini_loader.py --build-index")
        return
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute(
        "SELECT dataset, fs, dt_sec, nt, file_count, first_start, last_end, description FROM datasets"
    )
    print("=== Santorini DAS 本地索引概览 ===")
    for r in cur.fetchall():
        print(f"- {r[0]:16s} | fs={r[1]:8.4f} Hz (dt={r[2]:6.3f}s) | 文件数={r[4]:6d} | {r[5]} ~ {r[6]}")
        print(f"  说明: {r[7]}")
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Santorini DAS 本地索引与快速检索工具")
    parser.add_argument("--build-index", action="store_true", help="扫描远程目录并构建本地 SQLite 时间索引")
    parser.add_argument("--summary", action="store_true", help="显示本地索引的数据集概览")
    parser.add_argument("--dataset", default="40Hz", choices=list(DATASETS.keys()) + ["40Hz_float64_all"])
    parser.add_argument("--query", nargs=2, metavar=("T_START", "T_END"), help="按 UTC 起止时间查询匹配的 HDF5 文件")
    args = parser.parse_args()

    if args.build_index:
        build_index(include_float64=True)
    elif args.query:
        res = query_files(args.query[0], args.query[1], dataset=args.dataset)
        print(f"匹配到 {len(res)} 个文件 (dataset={args.dataset}):")
        for r in res[:20]:
            print(f"  {r['start_iso']} ~ {r['end_iso']} -> {r['abs_path']}")
        if len(res) > 20:
            print(f"  ... 共 {len(res)} 个文件")
    else:
        print_summary()
