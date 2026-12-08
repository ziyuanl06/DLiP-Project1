"""Training-step speed of the replication or twist model on this GPU, without the real data.

Run ON A POD after scripts/setup_gpu.sh, from the repo folder:
    source ~/venv/bin/activate
    python scripts/gpu_bench.py --config notebooks/config/replication_replication_v1.json
    python scripts/gpu_bench.py --config notebooks/config/twist_twist_lstm_v1.json   # twist model

Uses random batches with realistic game lengths (padded to max_moves = 100, as in training), so
the data does not have to be copied to the pod first. Compare the ms/step between GPUs to decide
where to train. Measured 2026-12-06 on an RTX 4090 (shared): 107 ms/step.
A config with "twist_name" (notebooks/2_twist.ipynb) times the twist model: unidirectional, a
prediction and the masked loss at every ply.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import tensorflow as tf
import keras

import load_data_twist
import model_rep
import model_twist
import train_rep
import train_twist


def main():
    parser = argparse.ArgumentParser(description="Training-step speed on this GPU.")
    parser.add_argument("--config", required=True, help="CONFIG JSON from notebooks/config/")
    parser.add_argument("--steps", type=int, default=50, help="timed steps")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    names = [tf.config.experimental.get_device_details(g).get("device_name", g.name) for g in gpus]
    print(f"tensorflow {tf.__version__}, keras {keras.__version__}, GPU: {names or 'none'}")

    cfg = train_rep.load_config(args.config)
    twist = "twist_name" in cfg
    build, compile_model = ((model_twist.build_model, train_twist.compile_model) if twist
                            else (model_rep.build_model, train_rep.compile_model))
    print("model:", "twist (per ply)" if twist else "replication")
    B, T = cfg["training"]["batch_size"], cfg["model"]["max_moves"]
    rng = np.random.default_rng(0)
    lengths = np.minimum(rng.integers(20, 160, B), T).astype("int32")    # many games are shorter than T
    pad = np.arange(T)[None, :] >= lengths[:, None]
    boards = (rng.random((B, T, 8, 8, 12)) < 0.05).astype("float32")
    boards[pad] = 0
    clocks = rng.normal(size=(B, T, 1)).astype("float32")
    clocks[pad] = 0
    x = {"boards": tf.constant(boards), "clocks": tf.constant(clocks), "lengths": tf.constant(lengths)}
    y = rng.normal(size=(B, 2)).astype("float32")
    y = tf.constant(load_data_twist.per_ply_targets(y, lengths, T) if twist else y)

    keras.utils.set_random_seed(cfg["seed"])
    model = compile_model(build(cfg), cfg)
    t0 = time.time()
    model.train_on_batch(x, y)
    print(f"first step (builds the graph): {time.time() - t0:.1f} s")
    for _ in range(5):
        model.train_on_batch(x, y)
    t0 = time.time()
    for _ in range(args.steps):
        model.train_on_batch(x, y)
    ms = (time.time() - t0) / args.steps * 1000
    steps = 864_000 // B
    print(f"training step: {ms:.1f} ms -> {steps:,} steps per full epoch = {ms * steps / 60000:.0f} min "
          f"(without validation and data loading)")


if __name__ == "__main__":
    main()
