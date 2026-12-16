"""Paired training step timings on synthetic inputs. Excludes data loading and validation."""

import argparse
import statistics
import time

import torch

import script_setup  # noqa: F401
from raabta_mvs.feature_extraction import build_feature_schema
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.training import compute_ctc_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(20)
    device = torch.device(args.device)
    schema = build_feature_schema("mvs_core_hand_shape").describe()
    model = RaabtaMVS(schema["dimension"], 120, dict(spatial_encoder="ctr_gcn_stja", hand_shape_branch=True), schema).to(device)
    spatial = model.encoder.spatial_encoder
    lengths = torch.tensor([160, 101, 68, 87, 127, 73, 143, 108, 117, 98, 110, 102, 119, 143, 104, 109])
    size, frames = len(lengths), int(lengths.max())
    features = torch.randn(size, frames, schema["dimension"], device=device)
    features[..., spatial.validity] = torch.rand(size, frames, 89, device=device) > .15
    features[..., spatial.hand_shape_validity] = torch.rand(size, frames, 2, device=device) > .2
    labels = torch.randint(1, 120, (size, 5))
    batch = dict(target_sequences=labels.tolist(), flattened_ctc_targets=labels.flatten(),
                 target_lengths=torch.full((size,), 5, dtype=torch.long))
    print("Device", device, "real frames", lengths.sum().item(), "padded size", size * frames, flush=True)
    samples = {False: [], True: []}
    for pair in range(args.pairs + 1):
        for skip in ([True, False] if pair % 2 else [False, True]):
            torch.manual_seed(41 + pair)
            model.encoder.skip_graph_padding = skip
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            output, sizes = model(features, lengths)
            loss, _, _ = compute_ctc_loss(output, sizes, batch)
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ms = (time.perf_counter() - started) * 1000
            if pair:
                samples[skip].append(ms)
            else:
                results = [output.detach(), loss.detach()] + [p.grad.detach() for p in model.parameters()]
                if not skip:
                    baseline = results
                else:
                    diffs = [float((a - b).abs().max()) for a, b in zip(results, baseline)]
                    print("Max differences in output, loss and gradients", *diffs[:2], max(diffs[2:]), flush=True)
                    for a, b in zip(results, baseline):
                        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
            del output, loss
    for skip, rows in samples.items():
        print(f"skip_graph_padding={skip} median {statistics.median(rows):.1f} ms", [round(t) for t in rows])


if __name__ == "__main__":
    main()
