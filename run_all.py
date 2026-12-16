"""Whole Step-1 pipeline in one command, for Windows, macOS or Linux. Finished runs are skipped,
so you can stop it (Ctrl+C) and start it again at any time.

    python run_all.py --seeds 0 1 2        # pilot: 3 seeds x 4 arms
    python run_all.py                      # full study: seeds 0-9
"""
import argparse
import os
import subprocess
import sys

ARMS = ["classical", "bottleneck", "matched", "hqcgan"]
HERE = os.path.dirname(os.path.abspath(__file__))


def run(args):
    print("\n>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-u"] + args, check=True, cwd=HERE)  # -u: epochs reach the log as they finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--epochs", type=int, default=50, help="keep at 50 to match the paper")
    ap.add_argument("--max-batches", type=int, default=0, help="debug only")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--head-norm", default="none", choices=["none", "layernorm"],
                    help="layernorm stops the 6-unit tanh head from saturating; use a separate --runs folder")
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("WARNING: PyTorch cannot see a GPU, so training will be very slow. "
              "Install the CUDA build of PyTorch (see README).", flush=True)
    else:
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    run(["test_quantum_equivalence.py"])
    if not os.path.exists(os.path.join(HERE, a.data_dir, "train_real.npy")):
        run(["prepare_data.py", "--out", a.data_dir])

    for s in a.seeds:  # seed-first so an interrupted study still has complete same-seed pairs
        for arm in ARMS:
            run(["train.py", "--arm", arm, "--seed", str(s), "--data-dir", a.data_dir, "--out", a.runs,
                 "--epochs", str(a.epochs), "--batch", str(a.batch), "--max-batches", str(a.max_batches), "--head-norm", a.head_norm])

    run(["evaluate.py", "--runs", a.runs, "--data-dir", a.data_dir, "--out", "results.csv"])
    run(["stats.py", "--results", "results.csv", "--runs", a.runs])
    print("\nDone. Open report.md and seed_plot.png in", HERE)


if __name__ == "__main__":
    main()
