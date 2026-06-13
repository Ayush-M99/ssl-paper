"""
Computational efficiency benchmark for the fusion model (Paper 2 §Results).

Reports, for the shared V0-V4 architecture (DistilBERT + EfficientNet-B0 + head):
  - parameter counts per submodule and total
  - FLOPs for one forward pass (via thop or fvcore if installed; else skipped)
  - measured inference latency (ms/sample) at batch 1 and 16, GPU and/or CPU,
    with warmup + averaged timed loop

These are architecture properties, so a trained checkpoint is NOT required —
this is runnable as soon as transformers + timm can build the encoders.

Emits:
  results/efficiency.json
  results/efficiency_table.tex   (LaTeX rows for the complexity table)

Usage:
  python scripts/benchmark_efficiency.py --config config/config_v2_ssl.yaml
  python scripts/benchmark_efficiency.py --runs 50 --batch-sizes 1 16
"""

import argparse
import json
import time
from pathlib import Path

import yaml


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def measure_latency(model, device, batch_size, seq_len, runs, warmup):
    import torch
    model.eval()
    input_ids = torch.randint(0, 30522, (batch_size, seq_len), device=device)
    attn      = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    pixels    = torch.randn(batch_size, 3, 224, 224, device=device)
    has_image = torch.ones(batch_size, dtype=torch.bool, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids, attn, pixels, has_image)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(input_ids, attn, pixels, has_image)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    total_samples = runs * batch_size
    return {
        'batch_size':       batch_size,
        'ms_per_batch':     round(elapsed / runs * 1000, 3),
        'ms_per_sample':    round(elapsed / total_samples * 1000, 4),
        'samples_per_sec':  round(total_samples / elapsed, 1),
    }


def compute_flops(model, device):
    """Try thop, then fvcore. Return GFLOPs for one batch-1 forward, or None."""
    import torch
    inp = (
        torch.randint(0, 30522, (1, 128), device=device),
        torch.ones((1, 128), dtype=torch.long, device=device),
        torch.randn(1, 3, 224, 224, device=device),
        torch.ones(1, dtype=torch.bool, device=device),
    )
    # thop
    try:
        from thop import profile
        macs, _ = profile(model, inputs=inp, verbose=False)
        return {'tool': 'thop', 'gflops': round(macs * 2 / 1e9, 3)}  # MACs*2 = FLOPs
    except Exception:  # noqa: BLE001
        pass
    # fvcore
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, inp).total()
        return {'tool': 'fvcore', 'gflops': round(flops / 1e9, 3)}
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser(description='Fusion efficiency benchmark')
    ap.add_argument('--config', default='config/config_v2_ssl.yaml')
    ap.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 16])
    ap.add_argument('--runs', type=int, default=50)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--cpu-too', action='store_true',
                    help='Also benchmark on CPU (slow)')
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    import torch
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from train_fusion_model import FusionModel

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    fm = cfg['FUSION_MODEL']

    print('Building fusion architecture (ImageNet/base init — weights irrelevant for cost)...')
    model = FusionModel(
        text_base_model=fm['BASE_TEXT_MODEL'],
        num_classes=fm['NUM_CLASSES'],
        image_feature_dim=fm['IMAGE_FEATURE_DIM'],
        text_feature_dim=fm['TEXT_FEATURE_DIM'],
        fusion_hidden_dim=fm['FUSION_HIDDEN_DIM'],
        dropout=fm['DROPOUT'],
    )

    params = {
        'text_encoder':  count_params(model.text_encoder),
        'image_encoder': count_params(model.image_encoder),
        'fusion_head':   count_params(model.fusion_head),
        'total':         count_params(model),
    }
    print('Parameters:', {k: f'{v/1e6:.2f}M' for k, v in params.items()})

    devices = []
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))
    if args.cpu_too or not torch.cuda.is_available():
        devices.append(torch.device('cpu'))

    results = {'params': params, 'latency': {}, 'flops': None,
               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}

    for device in devices:
        model.to(device)
        results['flops'] = results['flops'] or compute_flops(model, device)
        dev_key = device.type
        results['latency'][dev_key] = []
        for bs in args.batch_sizes:
            lat = measure_latency(model, device, bs, fm['MAX_TEXT_LENGTH'],
                                  args.runs, args.warmup)
            results['latency'][dev_key].append(lat)
            print(f'[{dev_key}] bs={bs}: {lat["ms_per_sample"]} ms/sample, '
                  f'{lat["samples_per_sec"]} samp/s')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'efficiency.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # LaTeX rows
    L = ['% Auto-generated by scripts/benchmark_efficiency.py',
         f'% GPU: {results["gpu"]}']
    g = results['flops']['gflops'] if results['flops'] else '---'
    L.append(f'DistilBERT-base (text enc.)  & {params["text_encoder"]/1e6:.1f}M & --- \\\\')
    L.append(f'EfficientNet-B0 (image enc.) & {params["image_encoder"]/1e6:.1f}M & --- \\\\')
    L.append(f'Fusion head + gate           & {params["fusion_head"]/1e6:.2f}M & --- \\\\')
    L.append(f'Total (V0--V4)               & {params["total"]/1e6:.1f}M & {g} GFLOPs \\\\')
    if results['latency'].get('cuda'):
        for lat in results['latency']['cuda']:
            L.append(f'% latency bs={lat["batch_size"]}: '
                     f'{lat["ms_per_sample"]} ms/sample (GPU)')
    with open(out_dir / 'efficiency_table.tex', 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'\nWrote {out_dir/"efficiency.json"} and {out_dir/"efficiency_table.tex"}')


if __name__ == '__main__':
    main()
