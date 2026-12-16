"""Check saved pose results and measure repeat calls with and without loading the model."""

import argparse
import statistics
import time

import torch

import script_setup  # noqa: F401
from raabta_mvs.inference import prepare_inference, run_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-file")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("poses", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    options = dict(rejection_calibration_file=args.calibration_file)
    predict = prepare_inference(args.checkpoint, **options)
    if predict is None:
        parser.error("The checkpoint needs a sentence bank.")
    calls = {"reload": lambda p: run_inference(args.checkpoint, p, **options),
             "loaded": predict, "demo": torch.inference_mode()(predict)}
    elapsed = {k: [] for k in calls}
    model_ms = {k: [] for k in calls}
    for call in calls.values():
        call(args.poses[0])
    for i, pose in enumerate(args.poses):
        order = list(calls)
        if i % 2:
            order.reverse()
        reference = None
        for key in order[i % 3:] + order[:i % 3]:
            started = time.perf_counter()
            result = calls[key](pose)
            elapsed[key].append((time.perf_counter() - started) * 1000)
            timing = result.pop("timing_in_seconds", {})
            if "model_seconds" not in timing:
                raise RuntimeError(f"Model did not run on {pose}: {result.get('rejection_reason')}")
            model_ms[key].append(1000 * timing["model_seconds"])
            if reference is not None and result != reference:
                raise AssertionError(f"Different prediction for {pose} with {key}")
            reference = result
    print(f"All results match for {len(args.poses)} pose files.")
    for key in calls:
        print(f"{key} median {statistics.median(elapsed[key]):.2f} ms, model {statistics.median(model_ms[key]):.2f} ms")


if __name__ == "__main__":
    main()
