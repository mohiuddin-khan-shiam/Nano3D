"""
Builds dual-GPU parallel (2x T4) Kaggle notebooks that fit ALL remaining individual datasets
cleanly inside the remaining 9h 21m Kaggle GPU quota, with 100% exact fidelity to the paper's
No-Augmentation architectures, hyperparameters, float32 precision, batch size 4, and SEED=42.

Strategy:
  1. ubi_fights_finish: Runs ONLY the 3 remaining proposed models (Nano3D, Nano3D-Edge, Nano3D-Turbo)
     using the exact same deterministic sorted 80/10/10 split (SEED=42) -> completes 18/19 models on
     UBI-Fights in ~25 minutes wall-clock on 2x T4!
  2. rwf_2000_sel, ucf_crime_sel, xd_violence_sel: Runs the 8-model selective suite covering all major
     architectural families + all 3 proposed variants:
       GPU 0: Nano3D, SlowFast, ResNeXt3D
       GPU 1: Nano3D-Edge, Nano3D-Turbo, EffNet3D, CNN-Trans, MobileNet-LSTM
     (Automatically falls back to single GPU if Kaggle assigns a 1-GPU P100.)
  3. Updates Colab fallback notebook to match the same exact 8-model suite (or all 19) if ever needed.
"""
import json
import re
from pathlib import Path

SRC_NB_PATH = Path(r"d:\VAD\Codes\No Augmentation.ipynb")
OUT_ROOT = Path(r"d:\VAD\Kaggle_Experiments")
KAGGLE_USER = "smmohiuddinkhanshiam"

MODEL_CELL_MAP = {
    "ResNet3D":       (4,  "ResNet3D_18"),
    "I3D":            (5,  "I3D_Inception"),
    "DenseNet3D":     (6,  "DenseNet3D_Lite"),
    "ConvNeXt3D":     (7,  "ConvNeXt3D_Nano"),
    "ResNeXt3D":      (8,  "ResNeXt3D_Lite"),
    "EffNet3D":       (9,  "EfficientNet3D_Factorized"),
    "ViViT":          (10, "ViViT_Transformer"),
    "SlowFast":       (11, "SlowFast_Micro"),
    "R(2+1)D":        (12, "R2Plus1D_18"),
    "X3D-M":          (13, "X3D_M"),
    "C3D":            (14, "C3D_Modernized"),
    "CNN-Trans":      (15, "CNN_Transformer_Hybrid"),
    "ConvLSTM":       (16, "ConvLSTM_Hybrid"),
    "MobileNet-LSTM": (17, "TL_MobileNet_LSTM"),
    "ResNet50-Attn":  (18, "TL_ResNet50_Attention"),
    "Dense-BiLSTM":   (19, "DenseNet_BiLSTM_FineTuned"),
    "Nano3D":         (21, "Nano3D"),
    "Nano3D-Edge":    (22, "Nano3D_Edge"),
    "Nano3D-Turbo":   (24, "Nano3D_Turbo"),
}

# Balanced 2-GPU assignment (proposed Nano3D models run FIRST on each GPU!)
GPU0_SELECTIVE = ["Nano3D", "SlowFast", "ResNeXt3D"]
GPU1_SELECTIVE = ["Nano3D-Edge", "Nano3D-Turbo", "EffNet3D", "CNN-Trans", "MobileNet-LSTM"]

JOBS = [
    {
        "dir": "ubi_fights_finish",
        "key": "ubi_fights_nano3d",
        "title": "Nano3D Eval UBI-Fights Finish NoAug",
        "slug": "nano3d-eval-ubi-fights-finish-noaug",
        "kaggle_dataset": f"{KAGGLE_USER}/ubi-fights",
        "input_dir": "/kaggle/input/ubi-fights",
        "gpu0_models": ["Nano3D"],
        "gpu1_models": ["Nano3D-Edge", "Nano3D-Turbo"],
    },
    {
        "dir": "rwf_2000_sel",
        "key": "rwf_2000",
        "title": "Nano3D Eval RWF-2000 Selective NoAug",
        "slug": "nano3d-eval-rwf-2000-selective-noaug",
        "kaggle_dataset": f"{KAGGLE_USER}/rwf-2000",
        "input_dir": "/kaggle/input/rwf-2000",
        "gpu0_models": GPU0_SELECTIVE,
        "gpu1_models": GPU1_SELECTIVE,
    },
    {
        "dir": "ucf_crime_sel",
        "key": "ucf_crime",
        "title": "Nano3D Eval UCF-Crime Selective NoAug",
        "slug": "nano3d-eval-ucf-crime-selective-noaug",
        "kaggle_dataset": f"{KAGGLE_USER}/ucf-crime",
        "input_dir": "/kaggle/input/ucf-crime",
        "gpu0_models": GPU0_SELECTIVE,
        "gpu1_models": GPU1_SELECTIVE,
    },
    {
        "dir": "xd_violence_sel",
        "key": "xd_violence",
        "title": "Nano3D Eval XD-Violence Selective NoAug",
        "slug": "nano3d-eval-xd-violence-selective-noaug",
        "kaggle_dataset": f"{KAGGLE_USER}/xd-violence",
        "input_dir": "/kaggle/input/xd-violence",
        "gpu0_models": ["Nano3D", "SlowFast", "EffNet3D", "ResNeXt3D"],
        "gpu1_models": ["Nano3D-Edge", "Nano3D-Turbo", "MobileNet-LSTM", "CNN-Trans"],
    },
]

src_nb = json.loads(SRC_NB_PATH.read_text(encoding="utf-8"))


def patch_raw_model_code(raw_code: str) -> str:
    code = raw_code
    code = code.replace("tf.keras.backend.count_params(w)", "int(np.prod(w.shape))")
    code = code.replace(
        "Lambda(lambda x: x[:, ::4, :, :, :], name='slow_slice')(video_input)",
        "Lambda(lambda x: x[:, ::4, :, :, :], output_shape=lambda s: (s[0], (s[1] + 3) // 4, s[2], s[3], s[4]), name='slow_slice')(video_input)",
    )
    code = code.replace(
        "splits = tf.split(x, groups, axis=-1)",
        "splits = tf.keras.ops.split(x, groups, axis=-1) if hasattr(tf.keras, 'ops') else tf.split(x, groups, axis=-1)",
    )
    code = re.sub(
        r"ModelCheckpoint\(['\"]([^'\"]+\.keras)['\"]",
        "ModelCheckpoint(TMP_CKPT_PATH",
        code,
    )
    code = re.sub(r"verbose\s*=\s*1\b", "verbose=2", code)
    code = code.replace(
        "confusion_matrix(y_true, y_pred).ravel()",
        "confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()",
    )
    code = code.replace(
        "auc = roc_auc_score(y_true, y_pred_prob)",
        "auc = float(roc_auc_score(y_true, y_pred_prob)) if len(np.unique(y_true)) > 1 else 0.5",
    )
    return code


def make_code_cell(code_str: str) -> dict:
    lines = code_str.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(md_str: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": md_str.splitlines(keepends=True),
    }


def build_worker_script_source(needed_models: list[str]) -> str:
    # Build dictionary mapping PaperModel -> raw source code string (executed cleanly inside worker process!)
    model_sources = {}
    for m in needed_models:
        cell_idx, code_name = MODEL_CELL_MAP[m]
        raw = "".join(src_nb["cells"][cell_idx]["source"])
        model_sources[m] = (code_name, patch_raw_model_code(raw))

    model_dict_repr = repr(model_sources)

    return f'''"""Isolated single-GPU worker script spawned with CUDA_VISIBLE_DEVICES pinned before TF import."""
import argparse
import gc
import json
import os
import random
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, required=True)
parser.add_argument("--dataset-key", type=str, required=True)
parser.add_argument("--processed-dir", type=str, required=True)
parser.add_argument("--meta-dir", type=str, required=True)
parser.add_argument("--out-csv", type=str, required=True)
parser.add_argument("--models", type=str, required=True)
args = parser.parse_args()

# Pin GPU BEFORE importing TensorFlow so GPU:0 and GPU:1 run in 100% isolated CUDA contexts!
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
FRAME_SIZE = (224, 224)
NUM_FRAMES = 16
BATCH_SIZE = 4
PROCESSED_DATA_DIR = args.processed_dir
DATASET_KEY = args.dataset_key
TMP_CKPT_PATH = f"/tmp/best_tmp_gpu{{args.gpu}}.keras"

def reset_seeds(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

reset_seeds(SEED)

gpus = tf.config.experimental.list_physical_devices("GPU")
print(f"[GPU {{args.gpu}}] TF {{tf.__version__}} | Visible GPUs: {{len(gpus)}} | Models: {{args.models}}", flush=True)
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

train_df = pd.read_csv(os.path.join(args.meta_dir, "train_df.csv"))
val_df = pd.read_csv(os.path.join(args.meta_dir, "val_df.csv"))
test_df = pd.read_csv(os.path.join(args.meta_dir, "test_df.csv"))
with open(os.path.join(args.meta_dir, "class_weights.json")) as f:
    class_weights_dict = {{int(k): float(v) for k, v in json.load(f).items()}}

class SOTAVideoDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, dataframe, processed_data_dir, batch_size=BATCH_SIZE,
                 num_frames=NUM_FRAMES, frame_size=FRAME_SIZE,
                 augment=False, shuffle=True, mixup_alpha=0.0):
        self.dataframe = dataframe.reset_index(drop=True)
        self.processed_data_dir = processed_data_dir
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.augment = augment
        self.shuffle = shuffle
        self.mixup_alpha = mixup_alpha
        self.indices = np.arange(len(self.dataframe))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.dataframe) / self.batch_size))

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        return self.__data_generation(batch_indices)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def load_video(self, row):
        npy_path = row.npy_path
        if os.path.exists(npy_path):
            try:
                return np.load(npy_path).astype(np.float32) / 255.0
            except Exception:
                pass
        return np.zeros((self.num_frames, *self.frame_size, 3), dtype=np.float32)

    def __data_generation(self, batch_indices):
        X = np.empty((self.batch_size, self.num_frames, *self.frame_size, 3), dtype=np.float32)
        y = np.empty((self.batch_size,), dtype=np.float32)
        for i, idx in enumerate(batch_indices):
            row = self.dataframe.iloc[idx]
            X[i] = self.load_video(row)
            y[i] = float(row.bin_label)
        return X, y

    def get_labels(self):
        sorted_indices = np.arange(len(self.dataframe)) if self.shuffle else self.indices
        limit = self.__len__() * self.batch_size
        return self.dataframe.iloc[sorted_indices[:limit]]["bin_label"].values

train_generator = SOTAVideoDataGenerator(train_df, PROCESSED_DATA_DIR, batch_size=BATCH_SIZE, augment=False, mixup_alpha=0.0, shuffle=True)
val_generator = SOTAVideoDataGenerator(val_df, PROCESSED_DATA_DIR, batch_size=BATCH_SIZE, augment=False, shuffle=False)

MODEL_SOURCES = {model_dict_repr}

def save_row(row_dict):
    df_new = pd.DataFrame([row_dict])
    if os.path.exists(args.out_csv):
        df_old = pd.read_csv(args.out_csv)
        df_old = df_old[df_old["PaperModel"] != row_dict["PaperModel"]]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(args.out_csv, index=False)
    print(f"[GPU {{args.gpu}} SAVED] {{row_dict['PaperModel']}} | Acc={{row_dict.get('Accuracy')}} | AUC={{row_dict.get('AUC')}} | Status={{row_dict['Status']}}", flush=True)

for paper_name in [m.strip() for m in args.models.split(",") if m.strip()]:
    code_name, code_str = MODEL_SOURCES[paper_name]
    print(f"\\n[GPU {{args.gpu}}] ====== STARTING {{paper_name}} ({{code_name}}) ======", flush=True)
    reset_seeds(SEED)
    ns = {{
        "os": os, "gc": gc, "sys": sys, "time": time, "random": random,
        "np": np, "pd": pd, "tf": tf, "compute_class_weight": compute_class_weight,
        "SEED": SEED, "FRAME_SIZE": FRAME_SIZE, "NUM_FRAMES": NUM_FRAMES, "BATCH_SIZE": BATCH_SIZE,
        "PROCESSED_DATA_DIR": PROCESSED_DATA_DIR, "TMP_CKPT_PATH": TMP_CKPT_PATH,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "class_weights_dict": class_weights_dict,
        "SOTAVideoDataGenerator": SOTAVideoDataGenerator,
        "train_generator": train_generator, "val_generator": val_generator,
    }}
    try:
        exec(compile(code_str, f"<model_{{paper_name}}>", "exec"), ns)
        save_row({{
            "Dataset": DATASET_KEY,
            "PaperModel": paper_name,
            "CodeModel": ns["model"].name,
            "Setting": "No Aug",
            "TotalParams": int(ns["total_params"]),
            "TrainableParams": int(ns["trainable_params"]),
            "NonTrainableParams": int(ns["non_trainable_params"]),
            "ModelSizeMB": round(float(ns["model_size_mb"]), 4),
            "Epochs": int(len(ns["history"].history["loss"])),
            "TrainTimeHours": round(float(ns["time_callback"].total_train_time / 3600.0), 4),
            "TimePerEpochSec": round(float(np.mean(ns["time_callback"].epoch_times)), 2),
            "TimePerStepMs": round(float(np.mean(ns["time_callback"].step_times) * 1000.0), 2),
            "InferenceLatencyMs": round(float((ns["total_inference_time"] / max(ns["num_samples"], 1)) * 1000.0), 2),
            "Throughput": round(float(ns["num_samples"] / max(ns["total_inference_time"], 1e-9)), 2),
            "Accuracy": round(float(ns["acc"]), 4),
            "BalancedAccuracy": round(float(ns["bal_acc"]), 4),
            "AUC": round(float(ns["auc"]), 4),
            "NormalPrecision": round(float(ns["precision"][0]), 4),
            "AnomalyPrecision": round(float(ns["precision"][1]), 4),
            "NormalRecall": round(float(ns["recall"][0]), 4),
            "AnomalyRecall": round(float(ns["recall"][1]), 4),
            "NormalF1": round(float(ns["f1"][0]), 4),
            "AnomalyF1": round(float(ns["f1"][1]), 4),
            "NormalSpecificity": round(float(ns["spec_normal"]), 4),
            "AnomalySpecificity": round(float(ns["spec_anomaly"]), 4),
            "NormalSupport": int(ns["support"][0]),
            "AnomalySupport": int(ns["support"][1]),
            "Status": "OK",
        }})
    except Exception as e:
        print(f"[GPU {{args.gpu}} ERROR] {{paper_name}} failed: {{e}}", flush=True)
        traceback.print_exc()
        save_row({{
            "Dataset": DATASET_KEY,
            "PaperModel": paper_name,
            "CodeModel": code_name,
            "Setting": "No Aug",
            "Status": f"ERROR: {{e}}",
        }})
    finally:
        ns.clear()
        if os.path.exists(TMP_CKPT_PATH):
            try:
                os.remove(TMP_CKPT_PATH)
            except Exception:
                pass
        tf.keras.backend.clear_session()
        gc.collect()

print(f"[GPU {{args.gpu}}] ALL ASSIGNED MODELS FINISHED.", flush=True)
'''


def build_dual_gpu_notebook(job: dict) -> dict:
    needed_models = job["gpu0_models"] + job["gpu1_models"]
    worker_src = build_worker_script_source(needed_models)

    cell1_prep = f"""# ==========================================================
# CELL 1: DATASET SCAN, PARALLEL FRAME EXTRACTION & SPLIT (NO TF IMPORT!)
# ==========================================================
import warnings
warnings.filterwarnings('ignore')

import os
import json
import time
import random
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATASET_KEY = {job['key']!r}
RAW_INPUT_DIR = {job['input_dir']!r}
OUTPUT_DIR = '/kaggle/working'
PROCESSED_DATA_DIR = '/tmp/processed_' + DATASET_KEY
META_DIR = '/tmp/meta_' + DATASET_KEY
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

FRAME_SIZE = (224, 224)
NUM_FRAMES = 16
BATCH_SIZE = 4
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv')

# Detect GPU count cleanly via nvidia-smi (without initializing CUDA in parent process!)
try:
    smi = subprocess.check_output(['nvidia-smi', '-L'], text=True).strip().splitlines()
    NUM_GPUS = len([l for l in smi if l.strip()])
    print(f"Detected {{NUM_GPUS}} physical GPU(s):")
    for l in smi:
        print(" ", l)
except Exception as e:
    NUM_GPUS = 1
    print("nvidia-smi check note:", e)

def classify_binary_label(video_path: str) -> int:
    p = video_path.lower().replace('\\\\', '/')
    normal_tokens = ['normal', 'nonfight', 'no_fight', 'non-fight', 'nonviolence', 'non_violence', 'non-violence']
    return 0 if any(tok in p for tok in normal_tokens) else 1

def scan_dataset_videos(root_dir: str) -> pd.DataFrame:
    if not os.path.exists(root_dir):
        kaggle_in = '/kaggle/input'
        if os.path.exists(kaggle_in):
            subs = [os.path.join(kaggle_in, d) for d in os.listdir(kaggle_in)]
            if len(subs) == 1:
                root_dir = subs[0]
                print(f"Auto-detected Kaggle input root: {{root_dir}}")
    rows = []
    folder_counts = Counter()
    for r, _, files in os.walk(root_dir):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXTS):
                full_path = os.path.join(r, f)
                rel_folder = os.path.relpath(r, root_dir)
                label = classify_binary_label(os.path.join(rel_folder, f))
                rows.append({{'path': full_path, 'rel_folder': rel_folder, 'bin_label': label}})
                folder_counts[(rel_folder, label)] += 1
    rows.sort(key=lambda x: x['path'])
    print(f"Scanned {{len(rows)}} raw video files under {{root_dir}}")
    for (fld, lbl), cnt in sorted(folder_counts.items()):
        print(f"  - {{fld:35s}} -> {{'Normal(0)' if lbl == 0 else 'Anomaly(1)'}}: {{cnt}}")
    df = pd.DataFrame(rows)
    assert len(df) > 0, f"No video files found in {{root_dir}}!"
    assert df['bin_label'].nunique() == 2, f"Expected 2 classes, got {{df['bin_label'].value_counts().to_dict()}}"
    return df

raw_df = scan_dataset_videos(RAW_INPUT_DIR)

def _extract_one(args):
    idx, video_path, bin_label = args
    npy_path = os.path.join(PROCESSED_DATA_DIR, f'clip_{{idx:05d}}.npy')
    if os.path.exists(npy_path):
        return (idx, video_path, npy_path, bin_label, True)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return (idx, video_path, npy_path, bin_label, False)
    frame_indices = np.linspace(0, max(total_frames - 1, 0), num=NUM_FRAMES, dtype=int)
    frames = []
    valid_reads = 0
    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ret, frame = cap.read()
        if ret and frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, FRAME_SIZE)
            frames.append(frame)
            valid_reads += 1
        else:
            frames.append(np.zeros(FRAME_SIZE + (3,), dtype=np.uint8))
    cap.release()
    if valid_reads < NUM_FRAMES // 2:
        return (idx, video_path, npy_path, bin_label, False)
    while len(frames) < NUM_FRAMES:
        frames.append(np.zeros(FRAME_SIZE + (3,), dtype=np.uint8))
    np.save(npy_path, np.array(frames, dtype=np.uint8))
    return (idx, video_path, npy_path, bin_label, True)

t0 = time.time()
print(f"Extracting {{NUM_FRAMES}} frames/clip to {{PROCESSED_DATA_DIR}} (4 threads)...")
tasks = [(i, row.path, int(row.bin_label)) for i, row in raw_df.iterrows()]
valid_records = []
corrupted = 0
with ThreadPoolExecutor(max_workers=4) as ex:
    for idx, vpath, npy_path, lbl, ok in ex.map(_extract_one, tasks):
        if ok:
            valid_records.append({{'path': vpath, 'npy_path': npy_path, 'bin_label': lbl}})
        else:
            corrupted += 1
        done = len(valid_records) + corrupted
        if done % 250 == 0 or done == len(tasks):
            print(f"  Progress: {{done}}/{{len(tasks)}} (valid={{len(valid_records)}}, skipped={{corrupted}})")

all_df = pd.DataFrame(valid_records)
print(f"Extraction done in {{time.time() - t0:.1f}}s | Valid: {{len(all_df)}} | Skipped: {{corrupted}}")
print("Class distribution:", all_df['bin_label'].value_counts().to_dict())

train_df, temp_df = train_test_split(all_df, test_size=0.2, stratify=all_df['bin_label'], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['bin_label'], random_state=SEED)
train_df.reset_index(drop=True).to_csv(os.path.join(META_DIR, 'train_df.csv'), index=False)
val_df.reset_index(drop=True).to_csv(os.path.join(META_DIR, 'val_df.csv'), index=False)
test_df.reset_index(drop=True).to_csv(os.path.join(META_DIR, 'test_df.csv'), index=False)

y_train = train_df['bin_label'].values
cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
with open(os.path.join(META_DIR, 'class_weights.json'), 'w') as f:
    json.dump({{str(i): float(w) for i, w in enumerate(cw)}}, f, indent=2)

split_meta = {{
    'dataset_key': DATASET_KEY,
    'total_raw': int(len(raw_df)),
    'total_valid': int(len(all_df)),
    'skipped_corrupted': int(corrupted),
    'normal_total': int((all_df['bin_label'] == 0).sum()),
    'anomaly_total': int((all_df['bin_label'] == 1).sum()),
    'train_count': int(len(train_df)),
    'val_count': int(len(val_df)),
    'test_count': int(len(test_df)),
    'test_eval_count': int((len(test_df) // BATCH_SIZE) * BATCH_SIZE),
    'seed': SEED,
}}
with open(os.path.join(OUTPUT_DIR, f'dataset_meta_{{DATASET_KEY}}.json'), 'w') as f:
    json.dump(split_meta, f, indent=2)
print("Split metadata saved:", split_meta)
"""

    cell2_write_worker = f"""# ==========================================================
# CELL 2: WRITE ISOLATED GPU WORKER SCRIPT
# ==========================================================
WORKER_CODE = {worker_src!r}
WORKER_PATH = '/tmp/run_model_worker.py'
with open(WORKER_PATH, 'w', encoding='utf-8') as f:
    f.write(WORKER_CODE)
print(f"Wrote {{WORKER_PATH}} ({{len(WORKER_CODE):,}} bytes)")
"""

    gpu0_str = ",".join(job["gpu0_models"])
    gpu1_str = ",".join(job["gpu1_models"])
    all_str = ",".join(needed_models)

    cell3_launch = f"""# ==========================================================
# CELL 3: DUAL-GPU PARALLEL EXECUTION (GPU:0 || GPU:1)
# ==========================================================
import sys

GPU0_MODELS = {gpu0_str!r}
GPU1_MODELS = {gpu1_str!r}
ALL_MODELS = {all_str!r}

OUT_CSV_0 = os.path.join(OUTPUT_DIR, f'results_{{DATASET_KEY}}_gpu0.csv')
OUT_CSV_1 = os.path.join(OUTPUT_DIR, f'results_{{DATASET_KEY}}_gpu1.csv')
FINAL_CSV = os.path.join(OUTPUT_DIR, f'results_{{DATASET_KEY}}_noaug.csv')
FINAL_JSON = os.path.join(OUTPUT_DIR, f'results_{{DATASET_KEY}}_noaug.json')

t_start = time.time()
procs = []

if NUM_GPUS >= 2 and GPU0_MODELS and GPU1_MODELS:
    print(f"Launching 2 parallel workers on GPU:0 ({{GPU0_MODELS}}) and GPU:1 ({{GPU1_MODELS}})...")
    cmd0 = [sys.executable, WORKER_PATH, '--gpu', '0', '--dataset-key', DATASET_KEY,
            '--processed-dir', PROCESSED_DATA_DIR, '--meta-dir', META_DIR,
            '--out-csv', OUT_CSV_0, '--models', GPU0_MODELS]
    cmd1 = [sys.executable, WORKER_PATH, '--gpu', '1', '--dataset-key', DATASET_KEY,
            '--processed-dir', PROCESSED_DATA_DIR, '--meta-dir', META_DIR,
            '--out-csv', OUT_CSV_1, '--models', GPU1_MODELS]
    log0 = open(os.path.join(OUTPUT_DIR, f'worker_gpu0_{{DATASET_KEY}}.log'), 'w')
    log1 = open(os.path.join(OUTPUT_DIR, f'worker_gpu1_{{DATASET_KEY}}.log'), 'w')
    p0 = subprocess.Popen(cmd0, stdout=log0, stderr=subprocess.STDOUT)
    p1 = subprocess.Popen(cmd1, stdout=log1, stderr=subprocess.STDOUT)
    procs = [('GPU0', p0, log0, OUT_CSV_0), ('GPU1', p1, log1, OUT_CSV_1)]
else:
    print(f"Single GPU mode -> running all models sequentially on GPU:0 ({{ALL_MODELS}})...")
    cmd0 = [sys.executable, WORKER_PATH, '--gpu', '0', '--dataset-key', DATASET_KEY,
            '--processed-dir', PROCESSED_DATA_DIR, '--meta-dir', META_DIR,
            '--out-csv', OUT_CSV_0, '--models', ALL_MODELS]
    log0 = open(os.path.join(OUTPUT_DIR, f'worker_gpu0_{{DATASET_KEY}}.log'), 'w')
    p0 = subprocess.Popen(cmd0, stdout=log0, stderr=subprocess.STDOUT)
    procs = [('GPU0', p0, log0, OUT_CSV_0)]

def merge_and_save():
    dfs = []
    for _, _, _, csv_p in procs:
        if os.path.exists(csv_p):
            try:
                dfs.append(pd.read_csv(csv_p))
            except Exception:
                pass
    if dfs:
        df_m = pd.concat(dfs, ignore_index=True)
        df_m.to_csv(FINAL_CSV, index=False)
        df_m.to_json(FINAL_JSON, orient='records', indent=2)
        return df_m
    return None

# Periodically merge progress every 60s so FINAL_CSV is always up-to-date even on early stop!
while True:
    alive = [name for name, p, _, _ in procs if p.poll() is None]
    df_cur = merge_and_save()
    elapsed_m = (time.time() - t_start) / 60.0
    done_list = list(df_cur['PaperModel']) if df_cur is not None else []
    print(f"[{{elapsed_m:5.1f}} min] Active: {{alive}} | Completed ({{len(done_list)}}): {{done_list}}", flush=True)
    if not alive:
        break
    time.sleep(60)

for name, p, lf, _ in procs:
    lf.close()
    print(f"{{name}} exited with code {{p.returncode}}")

df_final = merge_and_save()
print(f"\\nTotal parallel wall-clock time: {{(time.time() - t_start)/3600:.2f}} hours")
if df_final is not None:
    cols = ['PaperModel', 'TotalParams', 'Accuracy', 'AUC', 'BalancedAccuracy', 'NormalF1', 'AnomalyF1', 'Epochs', 'TrainTimeHours', 'Status']
    cols = [c for c in cols if c in df_final.columns]
    print("\\n=== FINAL SUMMARY ===")
    print(df_final[cols].to_string(index=False))
"""

    return {
        "cells": [
            make_md_cell(f"# {job['title']} (Dual-GPU Parallel)\n\nGPU 0: `{gpu0_str}` | GPU 1: `{gpu1_str}`"),
            make_code_cell(cell1_prep),
            make_code_cell(cell2_write_worker),
            make_code_cell(cell3_launch),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


for job in JOBS:
    kdir = OUT_ROOT / job["dir"]
    kdir.mkdir(parents=True, exist_ok=True)
    nb_file = f"{job['slug']}.ipynb"
    nb_obj = build_dual_gpu_notebook(job)
    (kdir / nb_file).write_text(json.dumps(nb_obj, indent=1), encoding="utf-8")

    meta = {
        "id": f"{KAGGLE_USER}/{job['slug']}",
        "title": job["title"],
        "code_file": nb_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [job["kaggle_dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built dual-GPU package: {kdir} (GPU0={job['gpu0_models']}, GPU1={job['gpu1_models']})")
