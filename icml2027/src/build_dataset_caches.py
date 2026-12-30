"""Generates CPU-only Kaggle tensor-cache kernels for individual VAD datasets."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

ROOT = Path(r"d:\VAD\ICML2027\kernels")

DATASETS = [
    {
        "dir_name": "prep_scvd_tensors",
        "kernel_id": "smmohiuddinkhanshiam/scvd-tensors-16x224",
        "title": "SCVD Tensors 16x224",
        "dataset_source": "smmohiuddinkhanshiam/scvd-dataset",
        "key": "scvd",
    },
    {
        "dir_name": "prep_ubi_fights_tensors",
        "kernel_id": "smmohiuddinkhanshiam/ubi-fights-tensors-16x224",
        "title": "UBI Fights Tensors 16x224",
        "dataset_source": "smmohiuddinkhanshiam/ubi-fights",
        "key": "ubi_fights",
    },
    {
        "dir_name": "prep_rwf_2000_tensors",
        "kernel_id": "smmohiuddinkhanshiam/rwf-2000-tensors-16x224",
        "title": "RWF 2000 Tensors 16x224",
        "dataset_source": "smmohiuddinkhanshiam/rwf-2000",
        "key": "rwf_2000",
    },
]

TEMPLATE = '''"""CPU-only preprocessing kernel: decode {key} into memmapped uint8 tensors."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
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
MAX_WORKERS = 4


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
                rows.append({{"path": full_path, "filename": f, "rel_path": rel_path, "bin_label": label}})
                folder_counts[(rel_folder, label)] += 1
    rows.sort(key=lambda x: x["path"])
    print(f"Scanned {{len(rows)}} raw videos under {{root}}", flush=True)
    for (fld, lbl), cnt in sorted(folder_counts.items()):
        print(f"  - {{fld:40s}} -> {{'Normal(0)' if lbl == 0 else 'Anomaly(1)'}}: {{cnt}}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) > 0, f"No video files found under {{root}}!"
    assert df["bin_label"].nunique() == 2, f"Expected 2 classes, got {{df['bin_label'].value_counts().to_dict()}}"
    return df


def decode_one(args: tuple[int, str, str, int]) -> tuple[int, str, int, np.ndarray | None, int, int, bool]:
    idx, path_str, filename, lbl = args
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return idx, filename, lbl, None, 0, NUM_FRAMES, False
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return idx, filename, lbl, None, total_frames, NUM_FRAMES, False
    indices = np.linspace(0, max(total_frames - 1, 0), num=NUM_FRAMES, dtype=int)
    frames = np.zeros((NUM_FRAMES, FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    valid_reads = 0
    failed = 0
    for slot, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ret, frame = cap.read()
        if ret and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames[slot] = cv2.resize(rgb, FRAME_SIZE)
            valid_reads += 1
        else:
            failed += 1
    cap.release()
    if valid_reads < NUM_FRAMES // 2:
        return idx, filename, lbl, None, total_frames, failed, False
    return idx, filename, lbl, frames, total_frames, failed, True


def main() -> None:
    t_start = time.time()
    cv2.setNumThreads(1)
    usage = shutil.disk_usage(WORK_DIR)
    print(f"Dataset={{DATASET_KEY}} | Disk free={{usage.free/1e9:.2f}}GB", flush=True)

    raw_df = scan_videos(INPUT_ROOT)
    # First decode into temp split? We need exact valid list before stratified split!
    # Decode directly to /tmp/valid_clips.dat or per-clip uint8 .npy? Per-clip takes 2.4MB*N -> RWF 4.8GB fits in /tmp!
    tmp_dir = Path("/tmp/decoded_" + DATASET_KEY)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _decode_to_tmp(args):
        idx, path_str, filename, lbl = args
        _, _, _, frames, tot_f, failed, ok = decode_one((idx, path_str, filename, lbl))
        if ok and frames is not None:
            out_p = tmp_dir / f"{{idx:05d}}.npy"
            np.save(out_p, frames)
            return idx, filename, lbl, str(out_p), tot_f, failed, True
        return idx, filename, lbl, "", tot_f, failed, False

    tasks = [(i, r.path, r.filename, int(r.bin_label)) for i, r in raw_df.iterrows()]
    valid_rows = []
    skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for idx, fn, lbl, npy_p, tot_f, failed, ok in ex.map(_decode_to_tmp, tasks):
            if ok:
                valid_rows.append({{"orig_idx": idx, "filename": fn, "bin_label": lbl, "tmp_npy": npy_p, "orig_frames": tot_f, "failed_reads": failed}})
            else:
                skipped += 1
            done = len(valid_rows) + skipped
            if done % 250 == 0 or done == len(tasks):
                print(f"  Decoded {{done}}/{{len(tasks)}} (valid={{len(valid_rows)}}, skipped={{skipped}}, t={{time.time()-t_start:.1f}}s)", flush=True)

    all_df = pd.DataFrame(valid_rows).sort_values("orig_idx").reset_index(drop=True)
    print(f"Valid clips: {{len(all_df)}} | Skipped: {{skipped}}", flush=True)
    print("Class counts:", all_df["bin_label"].value_counts().sort_index().to_dict(), flush=True)

    train_df, temp_df = train_test_split(all_df, test_size=0.2, stratify=all_df["bin_label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["bin_label"], random_state=SEED)

    summary = {{
        "dataset_key": DATASET_KEY,
        "seed": SEED,
        "num_frames": NUM_FRAMES,
        "frame_size": list(FRAME_SIZE),
        "total_raw": int(len(raw_df)),
        "total_clips": int(len(all_df)),
        "skipped_corrupted": int(skipped),
        "total_class_counts": {{str(k): int(v) for k, v in all_df["bin_label"].value_counts().sort_index().items()}},
        "splits": {{}},
    }}

    for split_name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        sdf = sdf.reset_index(drop=True)
        n = len(sdf)
        out_npy = WORK_DIR / f"{{split_name}}_X.npy"
        mm = open_memmap(str(out_npy), mode="w+", dtype=np.uint8, shape=(n, NUM_FRAMES, FRAME_SIZE[1], FRAME_SIZE[0], 3))
        for i, p in enumerate(sdf["tmp_npy"].tolist()):
            mm[i] = np.load(p)
        mm.flush()
        del mm
        meta = pd.DataFrame({{
            "row_idx": np.arange(n, dtype=np.int32),
            "filename": sdf["filename"].values,
            "bin_label": sdf["bin_label"].astype(np.int32).values,
            "orig_frames": sdf["orig_frames"].astype(np.int32).values,
            "failed_reads": sdf["failed_reads"].astype(np.int32).values,
        }})
        meta.to_csv(WORK_DIR / f"{{split_name}}_meta.csv", index=False)
        summary["splits"][split_name] = {{
            "count": int(n),
            "normal": int((meta["bin_label"] == 0).sum()),
            "anomaly": int((meta["bin_label"] == 1).sum()),
            "file_size_gb": round(out_npy.stat().st_size / (1024 ** 3), 4),
        }}

    shutil.rmtree(tmp_dir, ignore_errors=True)
    summary["total_elapsed_sec"] = round(time.time() - t_start, 2)
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    for cfg in DATASETS:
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
        py_src = TEMPLATE.format(key=cfg["key"], key_repr=repr(cfg["key"]))
        py_path.write_text(py_src, encoding="utf-8")
        py_compile.compile(str(py_path), doraise=True)
        print(f"Built and syntax-checked {py_path}")


if __name__ == "__main__":
    main()
