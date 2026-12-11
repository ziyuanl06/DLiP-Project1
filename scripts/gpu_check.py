"""Checks the Keras model on the GPU before the full runs (Section 6.3).

Run ON THE POD, after scripts/setup_gpu.sh, from the repo folder:
    source ~/venv/bin/activate
    python scripts/gpu_check.py --config notebooks/config/replication_trial_run_1.json \
                                --data-dir ~/data/compact_games

On the GPU the LSTM layers run NVIDIA's cuDNN implementation instead of the CPU code, so the
checks from Section 5.2 are repeated here, above all the padding check. Plus:
  - the same model (same weights) on the GPU and on the CPU must give the same predictions
  - how long it takes to build one batch (if a GPU step is faster than that, use --workers)

TF32 (a faster, less exact float format on recent NVIDIA GPUs) is switched off for the checks,
so differences come from the model and not from rounding. Training keeps TensorFlow's default.

A config with "twist_name" (notebooks/2_twist.ipynb, Section 4.1.2) checks the twist model instead:
543,554 parameters (2a; 2b, "sequence_model": "transformer": 568,066), output (B, T, 2) compared at the real plies only, and causality (a game cut
after ply k gives the same predictions up to k):
    python scripts/gpu_check.py --config notebooks/config/twist_twist_lstm_v1.json \
                                --data-dir ~/data/compact_games
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # shared GPU: take only what is needed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import tensorflow as tf
import keras

import load_data
import model_rep
import model_twist
import train_rep
from compact_data import load_compact


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description="Check the Keras model on the GPU.")
    parser.add_argument("--config", required=True, help="CONFIG JSON from notebooks/config/")
    parser.add_argument("--data-dir", required=True, help="folder with the compact data")
    args = parser.parse_args()

    # 0. Versions and GPU
    gpus = tf.config.list_physical_devices("GPU")
    print(f"tensorflow {tf.__version__}, keras {keras.__version__}, numpy {np.__version__}")
    for g in gpus:
        print("GPU:", tf.config.experimental.get_device_details(g).get("device_name", g.name))
    results = [
        check("versions", (tf.__version__, keras.__version__, np.__version__) == ("2.18.1", "3.8.0", "1.26.4"),
              "same as on the Mac Studio"),
        check("GPU visible", len(gpus) > 0, f"{len(gpus)} GPU(s)"),
    ]
    if not gpus:
        sys.exit("No GPU: stop here.")
    tf.config.experimental.enable_tensor_float_32_execution(False)

    # 1. Data: one real padded batch of 32 training games
    cfg = train_rep.load_config(args.config)
    cfg["data"]["compact_dir"] = Path(args.data_dir)
    data = load_compact(cfg["data"]["compact_dir"], mmap=True)
    ids = train_rep.load_split_ids(cfg, trial=True)
    # "train" -> training batch size (32); the "val" datasets use the large validation batch size
    ds = load_data.make_datasets(data, {"train": ids["train"][:3200]}, cfg)["train"]
    x, _ = ds[0]
    B, T = x["boards"].shape[:2]

    # Replication or twist model (2_twist.ipynb): expected parameters, output shape, L2 penalties
    twist = "twist_name" in cfg
    transformer = twist and cfg["model"].get("sequence_model") == "transformer"
    if transformer:      # 2b, d_model 64, 3 blocks, 4 heads, ff_dim 256 (2_twist.ipynb 4.2.1)
        n_params, out_shape, n_penalties = (568_066, (B, T, 2), 73)
    elif twist:          # 2a, unidirectional LSTM
        n_params, out_shape, n_penalties = (543_554, (B, T, 2), 29)
    else:
        n_params, out_shape, n_penalties = (759_618, (B, 2), 38)
    print("model:", "twist 2b, causal Transformer (per ply)" if transformer
          else "twist 2a, LSTM (per ply)" if twist else "replication")
    real = np.arange(T)[None, :] < x["lengths"][:, None]               # (B, T) True = real ply

    def diff(a, b):
        """Max difference of two predictions; twist: only at the real plies of a (padded plies get outputs too)."""
        if not twist:
            return np.abs(a - b).max()
        n = a.shape[1]
        return np.abs(a - b[:, :n])[real[:, :n]].max()

    keras.utils.set_random_seed(cfg["seed"])
    model = (model_twist if twist else model_rep).build_model(cfg)

    # Compiled forward pass, like model.fit / model.predict run it (eager calls are slow on a GPU).
    def compiled(m, device):
        @tf.function(reduce_retracing=True)
        def f(inp):
            with tf.device(device):
                return m(inp, training=False)
        return lambda inp: keras.ops.convert_to_numpy(f(inp))

    predict_gpu = compiled(model, "/GPU:0")

    # 2. Parameters and output shape
    results.append(check("parameters", model.count_params() == n_params, f"{model.count_params():,}"))
    out_gpu = predict_gpu(x)
    results.append(check("output shape", out_gpu.shape == out_shape, str(out_gpu.shape)))

    # 3. Padding on the GPU
    #  a) the padding area (plies >= length) filled with random boards and clocks: if the mask
    #     works, nothing changes
    rng = np.random.default_rng(0)
    pad = np.arange(T)[None, :] >= x["lengths"][:, None]                 # (B, T) True = padding
    junk = dict(x)
    junk["boards"] = np.where(pad[:, :, None, None, None],
                              rng.integers(0, 2, x["boards"].shape).astype(x["boards"].dtype), x["boards"])
    junk["clocks"] = np.where(pad[:, :, None], rng.normal(size=x["clocks"].shape).astype(x["clocks"].dtype),
                              x["clocks"])
    d_junk = diff(predict_gpu(junk), out_gpu)
    results.append(check("padding ignored on GPU (junk)", d_junk < 1e-5,
                         f"{int(pad.sum()):,} padded plies filled with random values: max difference {d_junk:.1e}"))
    #  b) the same batch cut to its longest game instead of padded to T
    n_max = int(x["lengths"].max())
    short = {"boards": x["boards"][:, :n_max], "clocks": x["clocks"][:, :n_max], "lengths": x["lengths"]}
    d_short = diff(predict_gpu(short), out_gpu)
    results.append(check("padding ignored on GPU (length)", d_short < 1e-5,
                         f"padded to {n_max} vs. {T} plies: max difference {d_short:.1e}"))

    #  c) twist only, causality: every game cut after ply k = length // 2, as live during a game
    if twist:
        k = np.maximum(x["lengths"] // 2, 1).astype("int32")
        seen = np.arange(T)[None, :] < k[:, None]
        cut = {"boards": np.where(seen[..., None, None, None], x["boards"], 0),
               "clocks": np.where(seen[..., None], x["clocks"], 0), "lengths": k}
        d_cut = np.abs(predict_gpu(cut) - out_gpu)[seen].max()
        results.append(check("causality on GPU", d_cut < 1e-5,
                             f"games cut after ply k: max difference {d_cut:.1e} at the plies up to k"))

    # 4. GPU vs. CPU, same weights
    d = np.abs(out_gpu - compiled(model, "/CPU:0")(x)).max()
    results.append(check("GPU = CPU", d < 1e-4, f"max difference {d:.1e} (normalized ratings)"))

    # 5. Regularization penalties and save / load
    results.append(check("regularization penalties", len(model.losses) == n_penalties, str(len(model.losses))))
    with tempfile.TemporaryDirectory() as tmp:
        model.save(Path(tmp) / "check.keras")
        reloaded = keras.models.load_model(Path(tmp) / "check.keras")
    same = np.allclose(compiled(reloaded, "/GPU:0")(x), out_gpu)
    results.append(check("save / load", same, "identical predictions" if same else "different"))

    # 6. One validation batch with the config's validation batch size. The CNN gets
    #    batch size x T boards in one pass; 8192 games (819,200 boards) made cuDNN's pooling fail
    #    at the end of epoch 1 of the first full runs (2026-12-06), so check it here.
    val_bs = cfg["validation"]["batch_size"]
    val_ds = load_data.make_datasets(data, {"val": ids["val"][:val_bs]}, cfg)["val"]
    xv, _ = val_ds[0]
    try:
        n_val = predict_gpu(xv).shape[0]
        results.append(check("validation batch", n_val == val_bs,
                             f"{val_bs} games x {xv['boards'].shape[1]} plies in one pass"))
    except Exception as e:                              # e.g. CUDNN_STATUS_NOT_SUPPORTED
        results.append(check("validation batch", False,
                             f"{val_bs} games failed ({type(e).__name__}): lower validation batch_size"))

    # 7. Speed: building a batch (CPU) and one compiled forward pass (GPU)
    t0 = time.time()
    for k in range(1, 51):
        ds[k]
    ms_batch = (time.time() - t0) / 50 * 1000
    t0 = time.time()
    for _ in range(20):
        predict_gpu(x)
    ms_fwd = (time.time() - t0) / 20 * 1000
    print(f"[INFO] building one batch: {ms_batch:.1f} ms | GPU forward pass (no training): {ms_fwd:.1f} ms")
    print("       The timed trial epoch (train_rep.py / train_twist.py --trial --epochs 2) gives the real step time.")

    print()
    if all(results):
        print("All checks passed: the model can be trained on this GPU.")
    else:
        sys.exit("Some checks FAILED: do not start the full runs.")


if __name__ == "__main__":
    main()
