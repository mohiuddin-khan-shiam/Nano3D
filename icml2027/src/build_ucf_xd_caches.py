"""Generates hang-proof memmapped CPU tensor-cache kernels for UCF-Crime and XD-Violence."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

ROOT = Path(r"d:\VAD\ICML2027\kernels")

TARGETS = [
    {
        "dir_name": "prep_ucf_crime_tensors",
        "kernel_id": "smmohiuddinkhanshiam/ucf-crime-tensors-16x224",
        "title": "UCF Crime Tensors 16x224",
        "dataset_source": "smmohiuddinkhanshiam/ucf-crime",
        "key": "ucf_crime",
    },
    {
        "dir_name": "prep_xd_violence_tensors",
        "kernel_id": "smmohiuddinkhanshiam/xd-violence-tensors-16x224",
        "title": "XD Violence Tensors 16x224",
        "dataset_source": "smmohiuddinkhanshiam/xd-violence",
        "key": "xd_violence",
    },
]

TEMPLATE = '''"""Hang-proof CPU-only preprocessing kernel: decode {key} directly to memmap uint8 tensors."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import signal
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.model_selection import train_test_split

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
DATASET_KEY = {key_repr}
NUM_FRAMES = 16
FRAME_SIZE = (224, 224)
SEED = 42
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
CLIP_TIMEOUT_SEC = 25
NUM_WORKERS = 4


class _ClipTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _ClipTimeout()


def classify_binary_label(video_path: str) -> int:
    p = video_path.lower().replace("\\\\", "/")
    normal_tokens = [
        "normal",
        "nonfight",
        "no_fight",
        "non-fight",
        "nonviolence",
        "non_violence",
        "non-violence",
    ]
    return 0 if any(tok in p for tok in normal_tokens) else 1


def scan_videos(root: Path) -> pd.DataFrame:
    rows = []
    folder_counts = Counter()
    for r, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXTS):
                full_path = os.path.join(r, f)
                rel_folder = os.path.relpath(r, root)
                rel_path = os.path.join(rel_folder, f)
                label = classify_binary_label(rel_path)
                rows.append({"path": full_path, "filename": f, "bin_label": label})
                folder_counts[(rel_folder, label)] += 1
    rows.sort(key=lambda x: x["path"])
    print(f"Scanned {len(rows)} raw videos under {root}", flush=True)
    for (fld, lbl), cnt in sorted(folder_counts.items()):
        print(f"  - {fld:40s} -> {'Normal(0)' if lbl == 0 else 'Anomaly(1)'}: {cnt}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) > 0, f"No videos found under {root}!"
    assert df["bin_label"].nunique() == 2, f"Expected 2 classes, got {df['bin_label'].value_counts().to_dict()}"
    return df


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


def write_split(split_name: str, df: pd.DataFrame) -> dict:
    t0 = time.time()
    df = df.reset_index(drop=True).copy()
    n = len(df)
    npy_path = WORK_DIR / f"{split_name}_X.npy"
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
            if done % 250 == 0 or done == n:
                elapsed = time.time() - t0
                print(
                    f"[{DATASET_KEY}:{split_name}] {done}/{n} ({done/max(elapsed,1e-6):.1f} clips/s) "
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
            "orig_frames": orig_frames,
            "failed_reads": failed_reads,
            "timed_out": timed_out_arr,
        }
    )
    meta.to_csv(WORK_DIR / f"{split_name}_meta.csv", index=False)

    return {
        "count": int(n),
        "normal": int((meta["bin_label"] == 0).sum()),
        "anomaly": int((meta["bin_label"] == 1).sum()),
        "clips_with_failed_reads": int((meta["failed_reads"] > 0).sum()),
        "clips_timed_out": int(meta["timed_out"].sum()),
        "file_size_gb": round(npy_path.stat().st_size / (1024 ** 3), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t_start = time.time()
    usage = shutil.disk_usage(WORK_DIR)
    print(f"Dataset={DATASET_KEY} | Disk free={usage.free/1e9:.2f}GB", flush=True)

    all_df = scan_videos(INPUT_ROOT)
    train_df, temp_df = train_test_split(all_df, test_size=0.2, stratify=all_df["bin_label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["bin_label"], random_state=SEED)
    print(f"Split -> Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}", flush=True)

    summary = {
        "dataset_key": DATASET_KEY,
        "seed": SEED,
        "num_frames": NUM_FRAMES,
        "frame_size": list(FRAME_SIZE),
        "total_clips": int(len(all_df)),
        "total_class_counts": {str(k): int(v) for k, v in all_df["bin_label"].value_counts().sort_index().items()},
        "splits": {},
    }

    for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        summary["splits"][name] = write_split(name, sdf)

    total_gb = sum((WORK_DIR / f"{s}_X.npy").stat().st_size for s in ("train", "val", "test")) / (1024 ** 3)
    summary["total_output_gb"] = round(total_gb, 4)
    summary["total_elapsed_sec"] = round(time.time() - t_start, 2)
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    for cfg in TARGETS:
        kdir = ROOT / cfg["dir_name"]
        kdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": cfg["kernel_id"],
            "title": cfg["title"],
            "code_file": "prep_tensors.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": False,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [cfg["dataset_source"]],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        py_path = kdir / "prep_tensors.py"
        py_src = TEMPLATE.replace("{key}", cfg["key"]).replace("{key_repr}", repr(cfg["key"]))
        py_path.write_text(py_src, encoding="utf-8")
        py_compile.compile(str(py_path), doraise=True)
        print(f"Built and syntax-checked {py_path}")


if __name__ == "__main__":
    main()
