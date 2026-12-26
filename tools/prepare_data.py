"""Merge scene COCO shards without changing original annotations."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, separators=(',', ':'))
    tmp.replace(path)


def merge(root, split):
    result = dict(images=[], annotations=[], categories=[])
    image_ids, annotation_ids = set(), set()
    shards = sorted((root / 'annotations' / split).glob('*.json.gz'))
    if not shards:
        raise ValueError(f'No annotation shards: {split}')
    for shard in shards:
        with gzip.open(shard, 'rt') as f:
            data = json.load(f)
        if result['categories'] and result['categories'] != data['categories']:
            raise ValueError(f'Inconsistent categories: {shard}')
        result['categories'] = data['categories']
        for im in data['images']:
            if im['id'] in image_ids:
                raise ValueError(f'Duplicate image ID: {im["id"]}')
            image_ids.add(im['id'])
            for field in ('file_name', 'depth_file_name'):
                if not (root / im[field]).is_file():
                    raise FileNotFoundError(root / im[field])
            if (im['height'], im['width']) != (1024, 1024):
                raise ValueError(f'Unexpected image dimensions: {im["id"]}')
            result['images'].append(im)
        for ann in data['annotations']:
            if ann['id'] in annotation_ids:
                raise ValueError(f'Duplicate annotation ID: {ann["id"]}')
            annotation_ids.add(ann['id'])
            if ann['category_id'] != 1 or ann['area'] <= 0:
                raise ValueError(f'Invalid annotation: {ann["id"]}')
            result['annotations'].append(ann)
    if any(a['image_id'] not in image_ids for a in result['annotations']):
        raise ValueError('Annotation references missing image')
    write_json(root / 'annotations' / f'{split}.json', result)
    counts = Counter(a['image_id'] for a in result['annotations'])
    summary = dict(shards=len(shards), images=len(image_ids),
                   instances=len(annotation_ids),
                   small_instances=sum(a['area'] < 1024 for a in result['annotations']),
                   max_instances_per_image=max(counts.values(), default=0))
    # Spread smoke images over different scenes instead of selecting one view sequence.
    step = max(1, len(result['images']) // 16)
    selected = result['images'][::step][:16]
    selected_ids = {im['id'] for im in selected}
    subset = dict(images=selected,
                  annotations=[a for a in result['annotations'] if a['image_id'] in selected_ids],
                  categories=result['categories'])
    write_json(root / 'annotations' / f'{split}_smoke.json', subset)
    print(split, summary, flush=True)
    return summary, image_ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('data-seq'))
    args = parser.parse_args()
    summary = {}
    summary['train'], train_ids = merge(args.data_root, 'train')
    summary['val'], val_ids = merge(args.data_root, 'val')
    if train_ids & val_ids:
        raise ValueError('Overlapping train/val image IDs')
    write_json(Path('outputs/data_checks/summary.json'), summary)
