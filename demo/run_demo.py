"""Run the RGB-D baseline/improved comparison, then open the generated HTML."""
import argparse
import gc
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest():
    digest = hashlib.sha256()
    for directory in ('configs', 'rgbd', 'small_target'):
        for path in sorted((PACKAGE / directory).rglob('*.py')):
            digest.update(path.relative_to(PACKAGE).as_posix().encode())
            digest.update(path.read_bytes())
    runtime = PACKAGE / 'tools/runtime.py'
    digest.update(b'tools/runtime.py')
    digest.update(runtime.read_bytes())
    return digest.hexdigest()


def load_custom_gt(path, record):
    if path is None:
        return None
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if 'segmentation' in data:
        return [data]
    if 'counts' in data and 'size' in data:
        return [dict(segmentation=data)]
    annotations = data.get('annotations')
    if annotations is None:
        raise ValueError('GT must be COCO annotations, an annotation list, or an RLE object')
    images = data.get('images', [])
    matching = [image for image in images if str(image['id']) == str(record['id'])]
    if not matching:
        matching = [image for image in images
                    if Path(image['file_name']).name == Path(record['file_name']).name]
    if len(matching) != 1:
        if len(images) == 1:
            matching = images
        else:
            raise ValueError('Cannot identify GT image; use --sample-id with its COCO image ID')
    return [annotation for annotation in annotations if annotation['image_id'] == matching[0]['id']]


def select_records(args, parser):
    if bool(args.rgb) != bool(args.depth):
        parser.error('--rgb and --depth must be supplied together')
    if args.rgb:
        if args.depth_scale is None or args.depth_scale <= 0:
            parser.error('Custom RGB-D inputs require their positive --depth-scale (meters/code)')
        record = dict(id=args.sample_id or 'custom', file_name=str(args.rgb.resolve()),
                      depth_file_name=str(args.depth.resolve()), depth_scale_m=args.depth_scale,
                      depth_invalid_code=args.invalid_code, sample_group='custom RGB-D input')
        return [record], {str(record['id']): load_custom_gt(args.gt, record)}, 'Custom RGB-D input; GT is optional.'
    if args.gt:
        parser.error('--gt is for custom --rgb/--depth inputs; use --annotations for dataset examples')
    annotation_path = args.annotations or args.data_root / 'annotations/val.json'
    data = json.loads(annotation_path.read_text())
    records = data['images']
    if args.sample_id:
        records = [record for record in records if str(record['id']) == args.sample_id]
        if not records:
            parser.error(f'Image ID {args.sample_id} is absent from {annotation_path}')
    by_image = defaultdict(list)
    for annotation in data['annotations']:
        if not annotation.get('iscrowd', 0):
            by_image[str(annotation['image_id'])].append(annotation)
    selection_path = args.data_root / 'selection.json'
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        rows = (selection if isinstance(selection, list) else selection.get(
            'samples', selection.get('images', selection.get('records', []))))
        labels = {str(row.get('image_id', row.get('id'))): row.get('sample_group', 'selected validation')
                  for row in rows}
        for record in records:
            record.setdefault('sample_group', labels.get(str(record['id']), 'selected validation'))
    for record in records:
        record.setdefault('sample_group', 'selected validation')
    return records, by_image, ('Fixed packaged validation examples, including small-heavy and dense scenes; '
                               'selected for demonstration, not an unbiased full-val estimate. '
                               'No validation images are used for training; test has no GT.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=PACKAGE / 'examples')
    parser.add_argument('--annotations', type=Path, help='COCO file, default DATA_ROOT/annotations/val.json')
    parser.add_argument('--sample-id', help='Optional packaged image ID or custom COCO GT image ID')
    parser.add_argument('--output', type=Path, default=PACKAGE / 'reports/visualizations')
    parser.add_argument('--gpu', type=int, default=0, help='Physical GPU index; package defaults to GPU 0')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--rgb', type=Path, help='Custom RGB image')
    parser.add_argument('--depth', type=Path, help='Aligned uint16 depth PNG for the custom RGB')
    parser.add_argument('--depth-scale', type=float, help='Custom image scale in meters per depth code')
    parser.add_argument('--invalid-code', type=int, default=0)
    parser.add_argument('--gt', type=Path, help='Optional custom COCO GT, annotation list, or compressed RLE JSON')
    parser.add_argument('--refresh', action='store_true', help='Ignore cached predictions and rerun both models')
    parser.add_argument('--render-only', action='store_true', help='Use matching cached predictions; never initialize GPU')
    args = parser.parse_args()
    if args.gpu < 0 or args.refresh and args.render_only:
        parser.error('Invalid GPU index or incompatible --refresh/--render-only')
    args.data_root = args.data_root.resolve()
    args.output = args.output.resolve()
    records, annotations, sampling_note = select_records(args, parser)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'cases').mkdir(exist_ok=True)
    cache_dir = args.output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.output / '.matplotlib'))
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    # runtime is deliberately torch-free on import. Bootstrap before importing
    # Torch or any MMDetection component, and only if inference is needed.
    from tools.runtime import (bootstrap_cuda_environment, configure_device,
                               load_model, model_paths, predict_record)
    source_hash = source_digest()
    input_hashes = {}
    stems = {}
    for record in records:
        key = str(record['id'])
        stems[key] = re.sub(r'[^a-zA-Z0-9_-]', '_', key)
        rgb_path = args.data_root / record['file_name']
        depth_path = args.data_root / record['depth_file_name']
        input_hashes[key] = dict(rgb_sha256=digest_file(rgb_path), depth_sha256=digest_file(depth_path),
                                 depth_scale_m=record['depth_scale_m'],
                                 depth_invalid_code=record['depth_invalid_code'])
    predictions = {kind: {} for kind in ('baseline', 'improved')}
    pending = {}
    manifests = {}
    for kind in ('baseline', 'improved'):
        paths = model_paths(kind)
        model_hash = digest_file(paths['checkpoint'])
        manifests[kind] = dict(checkpoint_sha256=model_hash, source_sha256=source_hash,
                                config_sha256=digest_file(paths['config']), prediction_score_threshold=.05)
        pending[kind] = []
        for record in records:
            key = str(record['id'])
            expected = dict(**manifests[kind], **input_hashes[key])
            cache_path = cache_dir / f'{stems[key]}_{kind}.json'
            cached = json.loads(cache_path.read_text()) if cache_path.exists() and not args.refresh else None
            if cached and cached.get('provenance') == expected:
                predictions[kind][key] = cached['predictions']
                print(f'CACHE {kind}: image {key}', flush=True)
            else:
                if args.render_only:
                    raise RuntimeError(f'No matching cached predictions: {cache_path}; rerun without --render-only')
                pending[kind].append((record, cache_path, expected))
    if any(pending.values()):
        bootstrap_cuda_environment(device=args.device)
        configure_device(gpu=args.gpu, device=args.device)
        import torch
        torch.set_num_threads(2)
        for kind in ('baseline', 'improved'):
            if not pending[kind]:
                continue
            print(f'Loading {kind} model; physical GPU {args.gpu}, device {args.device}', flush=True)
            model = load_model(kind, gpu=args.gpu, device=args.device, data_root=args.data_root)
            for index, (record, cache_path, provenance) in enumerate(pending[kind], 1):
                values = predict_record(model, record, args.data_root, kind, score_threshold=.05)
                predictions[kind][str(record['id'])] = values
                cache_path.write_text(json.dumps(dict(image_id=record['id'], provenance=provenance,
                                                       predictions=values), separators=(',', ':')) + '\n')
                print(f'{kind}: {index}/{len(pending[kind])}, image {record["id"]}, '
                      f'{len(values)} predictions at score >=0.05', flush=True)
            del model
            gc.collect()
            if args.device == 'cuda':
                torch.cuda.empty_cache()
    from visualize import render_case, write_outputs
    rendered = []
    for record in records:
        key = str(record['id'])
        result = render_case(record, annotations.get(key),
                             {kind: values[key] for kind, values in predictions.items()},
                             args.data_root, args.output, stems[key])
        rendered.append(result)
        print(f'RENDERED image {key}', flush=True)
    summary = write_outputs(rendered, args.output, sampling_note)
    (args.output / 'run_manifest.json').write_text(json.dumps(dict(
        models=manifests, inputs=input_hashes, image_ids=[record['id'] for record in records],
        source='Packaged val examples' if not args.rgb else 'Custom RGB-D input',
        device=args.device, physical_gpu=args.gpu if args.device == 'cuda' else None,
        thresholds=dict(prediction_cache=.05, visualization_score=.5, mask_iou=.5)), indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    print('Open:', args.output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
