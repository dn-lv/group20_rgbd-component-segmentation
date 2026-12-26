#!/usr/bin/env python3
"""Run portable RGB-D training, full validation, prediction or timed inference."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.runtime import (PACKAGE_ROOT, bootstrap_cuda_environment, build_config,
                           checkpoint_path, command_log, configure_device,
                           device_report, encode_instances, infer_record,
                           load_model, read_records, resolve_data_paths, synchronize)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('evaluate', 'train', 'predict', 'benchmark'))
    parser.add_argument('--model', choices=('baseline', 'improved'), default='improved')
    parser.add_argument('--data-root', type=Path, default=PACKAGE_ROOT / 'examples')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--gpu', type=int, default=0, help='Explicit physical GPU index; defaults to GPU 0')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--resume', action='store_true', help='Resume full training state, using --checkpoint or work-dir/last_checkpoint')
    parser.add_argument('--metadata', type=Path, help='Prediction/benchmark image metadata; defaults to data-root/test_images.json')
    parser.add_argument('--output', type=Path, help='Prediction CSV path')
    parser.add_argument('--score-threshold', type=float, default=.05)
    parser.add_argument('--limit', type=int, help='Only first N images; predictions are marked partial')
    parser.add_argument('--warmup', type=int, default=5, help='Benchmark warmup calls excluded from measured results')
    parser.add_argument('--repeats', type=int, default=3, help='Benchmark repetitions of selected images')
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and write resolved config without training or inference')
    args = parser.parse_args()
    if args.gpu < 0 or args.threads < 1 or not 0 <= args.score_threshold <= 1:
        parser.error('Invalid GPU, thread count or confidence threshold')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.warmup < 0 or args.repeats < 1:
        parser.error('--warmup must be nonnegative and --repeats positive')
    if args.resume and args.action != 'train':
        parser.error('--resume is only valid with train')
    if args.limit is not None and args.action in ('train', 'evaluate'):
        parser.error('Training and evaluation always use complete splits; --limit is only for predict/benchmark')
    if args.work_dir is None:
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
        args.work_dir = PACKAGE_ROOT / 'outputs' / f'{args.model}_{args.action}_{stamp}'
    args.work_dir = args.work_dir.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    if args.action == 'benchmark' and args.limit is None:
        args.limit = 20
    return args


def _records(args):
    paths = resolve_data_paths(args.data_root)
    metadata = args.metadata.expanduser().resolve() if args.metadata else paths['metadata']
    if not metadata.is_file():
        raise FileNotFoundError(f'Image metadata not found: {metadata}')
    records = read_records(metadata)
    total = len(records)
    if args.limit:
        records = records[:args.limit]
    return records, metadata, total


def _write_predictions(args, model, records, output, repeats=1, benchmark=False):
    """Time the same image-load/preprocess/model/postprocess scope as the project."""
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if benchmark:
        for index in range(args.warmup):
            infer_record(model, records[index % len(records)], args.data_root, args.model)
        synchronize(model)
    latencies = []
    instance_count = 0
    written_paths = []
    start = time.perf_counter()
    for repeat in range(repeats):
        destination = output if repeats == 1 else output.with_name(f'{output.stem}_repeat_{repeat+1}{output.suffix}')
        temporary = destination.with_suffix(destination.suffix + '.part')
        with temporary.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=('image_id', 'PredictionString'))
            writer.writeheader()
            for index, record in enumerate(records):
                synchronize(model)
                tick = time.perf_counter()
                result = infer_record(model, record, args.data_root, args.model)
                synchronize(model)
                latencies.append(time.perf_counter() - tick)
                predictions = encode_instances(result, args.score_threshold)
                writer.writerow(dict(image_id=record['id'], PredictionString=json.dumps(predictions, separators=(',', ':'))))
                instance_count += len(predictions)
                if (index + 1) % 20 == 0 or index + 1 == len(records):
                    print(f'{args.action}: {index+1}/{len(records)} images, repetition {repeat+1}/{repeats}', flush=True)
        temporary.replace(destination)
        written_paths.append(str(destination))
    end_to_end = time.perf_counter() - start
    # Prediction mirrors the existing submission timing convention: discard first
    # five only when at least one later image exists. Benchmark warms up separately.
    measured = latencies if benchmark or len(latencies) <= 5 else latencies[5:]
    report = dict(images=len(records), repetitions=repeats, instances=instance_count,
                  measured_calls=len(measured), total_prediction_calls=len(latencies),
                  warmup_calls=args.warmup if benchmark else min(5, max(0, len(latencies)-1)) if len(latencies)>5 else 0,
                  mean_inference_seconds=statistics.mean(measured),
                  median_inference_seconds=statistics.median(measured),
                  inference_images_per_second=1 / statistics.mean(measured),
                  end_to_end_seconds=end_to_end,
                  end_to_end_images_per_second=len(latencies) / end_to_end,
                  output=written_paths,
                  timing_scope='RGB/depth image loading + preprocessing + FP32 model + postprocessing; excludes RLE/CSV',
                  end_to_end_scope='all measured export calls including loading, model, RLE, CSV writing and atomic rename; excludes model loading and benchmark warmup')
    report.update(device_report(model))
    return report


def main():
    args = parse_args()
    if args.device == 'cuda' and not args.dry_run:
        bootstrap_cuda_environment(args.device)
    purpose = dict(train='Train on annotations/train.json, select checkpoint on complete val only.',
                   evaluate='Reload the selected checkpoint and evaluate annotations/val.json.',
                   predict='Export original-resolution compressed RLE masks for the supplied test metadata.',
                   benchmark='Measure identical model inference scope and actual CSV export cost.')[args.action]
    with command_log(args.work_dir, purpose):
        # Dry-run uses CPU and performs no forward passes or CUDA initialization.
        configure_device(args.gpu, 'cpu' if args.dry_run else args.device, args.threads)
        from mmdet.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        checkpoint = args.checkpoint
        if args.resume and checkpoint is None:
            marker = args.work_dir / 'last_checkpoint'
            if not marker.is_file():
                raise FileNotFoundError('--resume requires --checkpoint or an existing work-dir/last_checkpoint')
            checkpoint = Path(marker.read_text().strip())
            if not checkpoint.is_absolute():
                checkpoint = args.work_dir / checkpoint
        cfg = build_config(args.model, args.data_root, checkpoint=checkpoint,
                           work_dir=args.work_dir, training=args.action == 'train', resume=args.resume)
        cfg.dump(str(args.work_dir / 'resolved_config.py'))
        paths = resolve_data_paths(args.data_root)
        print(f'Model: {args.model}; checkpoint: {cfg.load_from}; data root: {paths["image_root"]}', flush=True)
        if args.action == 'evaluate' and not paths['val'].is_file():
            raise FileNotFoundError(f'Validation annotations not found: {paths["val"]}')
        records = metadata = total = None
        if args.action in ('predict', 'benchmark'):
            records, metadata, total = _records(args)
        if args.dry_run:
            result = dict(action=args.action, model=args.model, dry_run=True,
                          config=str(args.work_dir / 'resolved_config.py'), checkpoint=cfg.load_from,
                          train_annotations=str(paths['train']), val_annotations=str(paths['val']),
                          images=len(records) if records else None)
        elif args.action in ('train', 'evaluate'):
            from mmengine.runner import Runner
            runner = Runner.from_cfg(cfg)
            metrics = runner.train() if args.action == 'train' else runner.test()
            result = dict(action=args.action, model=args.model, checkpoint=cfg.load_from,
                          work_dir=str(args.work_dir), metrics=metrics if args.action == 'evaluate' else None)
        else:
            model = load_model(args.model, args.gpu, args.device, checkpoint=cfg.load_from,
                               data_root=args.data_root, threads=args.threads)
            if model.data_preprocessor.device.type == 'cuda':
                import torch
                torch.cuda.reset_peak_memory_stats()
            output = args.output or args.work_dir / ('benchmark_predictions.csv' if args.action == 'benchmark' else f'predictions_{args.model}.csv')
            result = _write_predictions(args, model, records, output,
                                        repeats=args.repeats if args.action == 'benchmark' else 1,
                                        benchmark=args.action == 'benchmark')
            result.update(action=args.action, model=args.model, checkpoint=cfg.load_from,
                          checkpoint_bytes=Path(cfg.load_from).stat().st_size,
                          metadata=str(metadata), partial=len(records) != total,
                          score_threshold=args.score_threshold)
            if args.action == 'predict':
                Path(result['output'][0]).with_suffix('.metrics.json').write_text(json.dumps(result, indent=2))
        (args.work_dir / 'results.json').write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
