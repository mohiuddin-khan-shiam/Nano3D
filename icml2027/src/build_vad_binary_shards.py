"""Generates 3 hang-proof parallel CPU tensor-cache shard kernels for VAD-Binary.

Shards share the exact deterministic sorted file list and stratified 80/10/10 split (SEED=42):
  - shard0:  train rows [0 : mid]     -> train_0_X.npy, train_0_meta.csv, summary.json
  - shard1:  train rows [mid : end]   -> train_1_X.npy, train_1_meta.csv, summary.json
  - valtest: val (453) + test (454)   -> val_X.npy, val_meta.csv, test_X.npy, test_meta.csv, summary.json

Uses multiprocessing.Pool(maxtasksperchild=150) + per-clip signal.alarm(25) timeout
+ fast CAP_PROP_POS_MSEC seeking for long videos (>300 frames).
"""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

ROOT = Path(r"d:\VAD\ICML2027\kernels")

SHARDS = [
    {
        "dir_name": "prep_vad_shard0",
        "kernel_id": "smmohiuddinkhanshiam/vad-binary-shard0-16x224",
        "title": "VAD Binary Shard0 16x224",
        "mode": "train_0",
    },
    {
        "dir_name": "prep_vad_shard1",
        "kernel_id": "smmohiuddinkhanshiam/vad-binary-shard1-16x224",
        "title": "VAD Binary Shard1 16x224",
        "mode": "train_1",
    },
    {
        "dir_name": "prep_vad_valtest",
        "kernel_id": "smmohiuddinkhanshiam/vad-binary-valtest-16x224",
        "title": "VAD Binary ValTest 16x224",
        "mode": "valtest",
    },
]

TEMPLATE = '''"""Fast hang-proof CPU preprocessing shard for VAD-Binary: mode={mode}."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import shutil
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.model_selection import train_test_split

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
MODE = {mode_repr}
NUM_FRAMES = 16
FRAME_SIZE = (224, 224)
SEED = 42
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
CLIP_TIMEOUT_SEC = 25
NUM_WORKERS = 4


class _ClipTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _ClipTimeout()


def parse_source_tag(filename: str) -> str:
    upper = filename.upper()
    if "RWF2000" in upper or "RWF-2000" in upper or "RWF_" in upper:
        return "RWF2000"
    if "UCF" in upper:
        return "UCF"
    if "XDV" in upper or "XD-" in upper or "_XD_" in upper or "XDVIOL" in upper:
        return "XD"
    if "UBI" in upper:
        return "UBI"
    if "SCVD" in upper:
        return "SCVD"
    m = re.match(r"MD_Binary_[^_]+_([^_]+)_", filename, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return "UNKNOWN"


def find_class_dirs(root: Path) -> tuple[Path, Path]:
    anom_dir = None
    norm_dir = None
    for dirpath, _, _ in os.walk(root):
        dp = Path(dirpath)
        name = dp.name.lower()
        if name == "anomaly" and anom_dir is None:
            anom_dir = dp
        elif name == "normal" and norm_dir is None:
            norm_dir = dp
        if anom_dir is not None and norm_dir is not None:
            return anom_dir, norm_dir
    raise FileNotFoundError(f"Could not find Anomaly/ and Normal/ under {root}")


def _decode_worker(args: tuple[int, str]) -> tuple[int, np.ndarray, int, int, int]:
    idx, path_str = args
    cv2.setNumThreads(1)
    frames = np.zeros((NUM_FRAMES, FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    timed_out = 0
    failed = 0
    total_frames = 0
    cap = None

    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(CLIP_TIMEOUT_SEC)

    try:
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            return idx, frames, 0, NUM_FRAMES, 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames <= 0:
            return idx, frames, 0, NUM_FRAMES, 0
        indices = np.linspace(0, max(total_frames - 1, 0), num=NUM_FRAMES, dtype=int)
        use_msec = fps > 0.0 and total_frames > 300

        for slot, fi in enumerate(indices):
            ret = False
            frame = None
            if use_msec:
                cap.set(cv2.CAP_PROP_POS_MSEC, (float(fi) / fps) * 1000.0)
                ret, frame = cap.read()
            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ret, frame = cap.read()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames[slot] = cv2.resize(rgb, FRAME_SIZE)
            else:
                failed += 1
    except _ClipTimeout:
        timed_out = 1
        failed = max(failed, int((frames.sum(axis=(1, 2, 3)) == 0).sum()))
    except Exception:
        failed = NUM_FRAMES
    finally:
        if has_alarm:
            signal.alarm(0)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return idx, frames, total_frames, failed, timed_out


def write_split(split_tag: str, df: pd.DataFrame) -> dict:
    t0 = time.time()
    df = df.reset_index(drop=True).copy()
    n = len(df)
    npy_path = WORK_DIR / f"{split_tag}_X.npy"
    mm = open_memmap(
        str(npy_path),
        mode="w+",
        dtype=np.uint8,
        shape=(n, NUM_FRAMES, FRAME_SIZE[1], FRAME_SIZE[0], 3),
    )

    orig_frames = np.zeros(n, dtype=np.int32)
    failed_reads = np.zeros(n, dtype=np.int32)
    timed_out_arr = np.zeros(n, dtype=np.int32)

    tasks = [(i, p) for i, p in enumerate(df["path"].tolist())]
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    done = 0
    with ctx.Pool(processes=NUM_WORKERS, maxtasksperchild=150) as pool:
        for idx, frames, tot_f, n_fail, tout in pool.imap_unordered(_decode_worker, tasks, chunksize=4):
            mm[idx] = frames
            orig_frames[idx] = tot_f
            failed_reads[idx] = n_fail
            timed_out_arr[idx] = tout
            done += 1
            if done % 200 == 0 or done == n:
                elapsed = time.time() - t0
                print(
                    f"[{split_tag}] {done}/{n} ({done/max(elapsed,1e-6):.1f} clips/s) "
                    f"timeouts={int(timed_out_arr.sum())}",
                    flush=True,
                )

    mm.flush()
    del mm

    meta = pd.DataFrame(
        {
            "row_idx": np.arange(n, dtype=np.int32),
            "filename": df["filename"].values,
            "bin_label": df["bin_label"].astype(np.int32).values,
            "source_tag": df["source_tag"].values,
            "orig_frames": orig_frames,
            "failed_reads": failed_reads,
            "timed_out": timed_out_arr,
        }
    )
    meta.to_csv(WORK_DIR / f"{split_tag}_meta.csv", index=False)

    return {
        "split_tag": split_tag,
        "count": int(n),
        "normal": int((meta["bin_label"] == 0).sum()),
        "anomaly": int((meta["bin_label"] == 1).sum()),
        "source_counts": {k: int(v) for k, v in meta["source_tag"].value_counts().sort_index().items()},
        "clips_with_failed_reads": int((meta["failed_reads"] > 0).sum()),
        "total_failed_frame_reads": int(meta["failed_reads"].sum()),
        "clips_timed_out": int(meta["timed_out"].sum()),
        "file_size_gb": round(npy_path.stat().st_size / (1024 ** 3), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t_start = time.time()
    usage = shutil.disk_usage(WORK_DIR)
    print(f"Mode={MODE} | Disk free={usage.free/1e9:.2f}GB", flush=True)

    anom_dir, norm_dir = find_class_dirs(INPUT_ROOT)
    rows = []
    for label, d in [(0, norm_dir), (1, anom_dir)]:
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                rows.append(
                    {
                        "path": str(p),
                        "filename": p.name,
                        "bin_label": label,
                        "source_tag": parse_source_tag(p.name),
                    }
                )
    all_df = pd.DataFrame(rows).sort_values(["bin_label", "filename"]).reset_index(drop=True)
    train_df, temp_df = train_test_split(all_df, test_size=0.2, stratify=all_df["bin_label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["bin_label"], random_state=SEED)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    mid = len(train_df) // 2
    print(f"Total={len(all_df)} | Train={len(train_df)} (mid={mid}) | Val={len(val_df)} | Test={len(test_df)}", flush=True)

    summary = {
        "mode": MODE,
        "seed": SEED,
        "total_clips": int(len(all_df)),
        "num_frames": NUM_FRAMES,
        "frame_size": list(FRAME_SIZE),
        "splits": {},
    }

    if MODE == "train_0":
        summary["splits"]["train_0"] = write_split("train_0", train_df.iloc[:mid])
    elif MODE == "train_1":
        summary["splits"]["train_1"] = write_split("train_1", train_df.iloc[mid:])
    elif MODE == "valtest":
        summary["splits"]["val"] = write_split("val", val_df)
        summary["splits"]["test"] = write_split("test", test_df)
    else:
        raise ValueError(f"Unknown MODE: {MODE}")

    summary["total_elapsed_sec"] = round(time.time() - t_start, 2)
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\\n=== SHARD SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    for cfg in SHARDS:
        kdir = ROOT / cfg["dir_name"]
        kdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": cfg["kernel_id"],
            "title": cfg["title"],
            "code_file": "prep_shard.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": False,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": ["smmohiuddinkhanshiam/vad-binary"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        py_path = kdir / "prep_shard.py"
        py_src = TEMPLATE.replace("{mode}", cfg["mode"]).replace("{mode_repr}", repr(cfg["mode"]))
        py_path.write_text(py_src, encoding="utf-8")
        py_compile.compile(str(py_path), doraise=True)
        print(f"Built and syntax-checked {py_path}")


if __name__ == "__main__":
    main()
