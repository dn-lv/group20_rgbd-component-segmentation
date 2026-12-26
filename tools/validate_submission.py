"""Validate all CSV rows against test metadata and decode every submitted mask."""
import argparse
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('submission', type=Path)
    parser.add_argument('--metadata', type=Path, default=Path('data-seq/test_images.json'))
    args = parser.parse_args()
    from pycocotools import mask as mask_utils
    expected = {str(im['id']): im for im in json.loads(args.metadata.read_text())['images']}
    seen, count = set(), 0
    with args.submission.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['image_id', 'PredictionString']:
            raise ValueError('Expected exactly image_id,PredictionString columns')
        for row in reader:
            image_id = row['image_id']
            if image_id in seen or image_id not in expected:
                raise ValueError(f'Duplicate or unknown image ID: {image_id}')
            seen.add(image_id)
            predictions = json.loads(row['PredictionString'])
            if not isinstance(predictions, list) or len(predictions) > 100:
                raise ValueError(f'Invalid instance list: {image_id}')
            for instance in predictions:
                score = instance['score']
                if instance['category_id'] != 1 or isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError(f'Invalid category/score: {image_id}')
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f'Invalid score: {image_id}')
                rle = instance['segmentation']
                if rle['size'] != [1024, 1024] or not isinstance(rle['counts'], str):
                    raise ValueError(f'Invalid compressed RLE: {image_id}')
                mask = mask_utils.decode(rle)
                if mask.shape != (1024, 1024) or not mask.any():
                    raise ValueError(f'Invalid mask: {image_id}')
                count += 1
    if seen != set(expected):
        raise ValueError(f'Missing {len(set(expected)-seen)} images')
    print(f'PASS: {len(seen)} images, {count} instances, every RLE decoded')


if __name__ == '__main__':
    main()
