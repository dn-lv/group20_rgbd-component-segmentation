"""Render RGB-D baseline/improved masks and reproducible fixed-threshold counts."""
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils

BASELINE = 'Mask2Former RGB-D baseline'
IMPROVED = 'Mask2Former RGB-D improved'


def canonical_annotation(annotation, shape):
    annotation = dict(annotation)
    segmentation = annotation['segmentation']
    if isinstance(segmentation, list):
        segmentation = mask_utils.merge(mask_utils.frPyObjects(segmentation, *shape))
    elif isinstance(segmentation.get('counts'), list):
        segmentation = mask_utils.frPyObjects(segmentation, *shape)
    if isinstance(segmentation['counts'], bytes):
        segmentation['counts'] = segmentation['counts'].decode('ascii')
    if list(segmentation['size']) != list(shape):
        raise ValueError('Annotation and RGB dimensions differ')
    annotation['segmentation'] = segmentation
    annotation['area'] = int(mask_utils.area(segmentation))
    annotation['bbox'] = mask_utils.toBbox(segmentation).tolist()
    return annotation


def evaluate(predictions, annotations, score_threshold=.5, iou_threshold=.5):
    predictions = sorted((prediction for prediction in predictions
                          if prediction['score'] >= score_threshold),
                         key=lambda prediction: prediction['score'], reverse=True)[:100]
    ious = (mask_utils.iou([prediction['segmentation'] for prediction in predictions],
                          [annotation['segmentation'] for annotation in annotations],
                          [0] * len(annotations))
            if predictions and annotations else np.zeros((len(predictions), len(annotations))))
    matches, used = {}, set()
    for prediction_index in range(len(predictions)):
        remaining = [index for index in range(len(annotations)) if index not in used]
        if remaining:
            best = max(remaining, key=lambda index: ious[prediction_index, index])
            if ious[prediction_index, best] >= iou_threshold:
                matches[prediction_index] = best
                used.add(best)
    small = {index for index, annotation in enumerate(annotations) if annotation['area'] < 1024}
    best_iou = ious.max(axis=0).tolist() if predictions else [0.] * len(annotations)
    false = [dict(prediction_index=index, score=prediction['score'],
                  best_gt_mask_iou=float(ious[index].max()) if annotations else 0.,
                  bbox=mask_utils.toBbox(prediction['segmentation']).tolist())
             for index, prediction in enumerate(predictions) if index not in matches]
    return dict(predictions=predictions, matches=matches, used=used, small=small,
                tp=len(matches), fp=len(predictions) - len(matches),
                fn=len(annotations) - len(matches), small_hits=len(small & used),
                best_gt_ious=best_iou, false_predictions=false,
                matched_ious=[float(ious[prediction_index, gt_index])
                              for prediction_index, gt_index in matches.items()])


def blend(image, mask, color, alpha=.55):
    image[mask] = image[mask] * (1 - alpha) + np.asarray(color) * alpha


def outline(image, mask, color, width=2):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, tuple(int(value) for value in color), width)


def depth_preview(raw, invalid_code):
    valid = raw != invalid_code
    preview = np.zeros(raw.shape, dtype=np.uint8)
    if valid.any():
        low, high = np.percentile(raw[valid], [1, 99])
        preview[valid] = (np.clip((raw[valid].astype(float) - low) /
                                 max(high - low, 1.), 0, 1) * 255).astype(np.uint8)
    return np.repeat(preview[:, :, None], 3, axis=2)


def crop_box(bbox, shape):
    x, y, width, height = bbox
    padding = max(18, int(max(width, height) * .3))
    return (max(0, int(x) - padding), max(0, int(y) - padding),
            min(shape[1], int(x + width) + padding),
            min(shape[0], int(y + height) + padding))


def save_zoom(path, box, panels, labels, title):
    canvas = Image.new('RGB', (1400, 410), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title, fill='black')
    for index, (panel, label) in enumerate(zip(panels, labels)):
        draw.text((index * 350 + 7, 25), label, fill='black')
        image = Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8)).crop(box)
        canvas.paste(image.resize((350, 350), resample=Image.Resampling.NEAREST),
                     (index * 350, 50))
    canvas.save(path, compress_level=3)


def render_case(record, annotations, predictions, data_root, output, stem,
                score_threshold=.5, iou_threshold=.5):
    rgb = np.asarray(Image.open(data_root / record['file_name']).convert('RGB')).copy()
    raw = np.asarray(Image.open(data_root / record['depth_file_name']))
    if raw.shape != rgb.shape[:2]:
        raise ValueError('RGB/depth size mismatch')
    has_gt = annotations is not None
    annotations = [canonical_annotation(annotation, raw.shape) for annotation in (annotations or [])]
    evaluations = {kind: evaluate(values, annotations, score_threshold, iou_threshold)
                   for kind, values in predictions.items()}
    colors = np.random.default_rng(42).integers(50, 245, size=(max(1, len(annotations)), 3))
    gt_view, changes = rgb.astype(float), rgb.astype(float)
    views = {kind: rgb.astype(float) for kind in evaluations}
    gt_masks = [mask_utils.decode(annotation['segmentation']).astype(bool)
                for annotation in annotations]
    for index, mask in enumerate(gt_masks):
        blend(gt_view, mask, colors[index])
        before, after = index in evaluations['baseline']['used'], index in evaluations['improved']['used']
        color = ([40, 220, 80] if before and after else [20, 210, 255] if after
                 else [255, 45, 45] if before else [140, 140, 140])
        blend(changes, mask, color, .65)
    predicted_masks = {}
    for kind, evaluation in evaluations.items():
        predicted_masks[kind] = [mask_utils.decode(prediction['segmentation']).astype(bool)
                                 for prediction in evaluation['predictions']]
        for index, mask in enumerate(predicted_masks[kind]):
            matched = evaluation['matches'].get(index)
            blend(views[kind], mask, colors[matched] if matched is not None else [235, 40, 235])
    if not has_gt:
        masks = {kind: np.logical_or.reduce(values) if values else np.zeros(raw.shape, bool)
                 for kind, values in predicted_masks.items()}
        blend(changes, masks['baseline'] & masks['improved'], [40, 220, 80])
        blend(changes, masks['improved'] & ~masks['baseline'], [20, 210, 255])
        blend(changes, masks['baseline'] & ~masks['improved'], [255, 45, 45])

    baseline, improved = evaluations['baseline'], evaluations['improved']
    gained, lost = improved['used'] - baseline['used'], baseline['used'] - improved['used']
    small = baseline['small']
    counts = dict(image_id=record['id'], sample_group=record.get('sample_group', 'custom'),
                  has_gt=has_gt, gt=len(annotations) if has_gt else None,
                  small_gt=len(small) if has_gt else None,
                  gained=len(gained) if has_gt else None, lost=len(lost) if has_gt else None,
                  small_gained=len(gained & small) if has_gt else None,
                  small_lost=len(lost & small) if has_gt else None)
    for kind, evaluation in evaluations.items():
        counts[kind + '_predictions'] = len(evaluation['predictions'])
        for metric in ('tp', 'fp', 'fn', 'small_hits'):
            counts[kind + '_' + metric] = evaluation[metric] if has_gt else None
    labels = ['RGB image', 'Depth: display p1/p99 normalized; invalid=black',
              f'GT: {len(annotations)} instances' if has_gt else 'GT not supplied',
              BASELINE, IMPROVED,
              'Green=both / Cyan=gained / Red=lost / Gray=neither' if has_gt
              else 'Foreground overlap only; GT matching unavailable']
    for index, kind in ((3, 'baseline'), (4, 'improved')):
        evaluation = evaluations[kind]
        labels[index] += (f' | TP {evaluation["tp"]}, FP {evaluation["fp"]}, '
                          f'small {evaluation["small_hits"]}/{len(small)}' if has_gt
                          else f' | {len(evaluation["predictions"])} predictions')
    panels = [rgb, depth_preview(raw, record['depth_invalid_code']), gt_view,
              views['baseline'], views['improved'], changes]
    canvas = Image.new('RGB', (1536, 1135), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f'Image {record["id"]} | score >= {score_threshold}, '
              f'mask IoU >= {iou_threshold} | fixed-threshold counts, not COCO AP', fill='black')
    draw.text((8, 22), 'Prediction colors follow matched GT; magenta = unmatched prediction.', fill='black')
    for index, panel in enumerate(panels):
        x, y = (index % 3) * 512, 42 + (index // 3) * 545
        draw.text((x + 5, y + 4), labels[index], fill='black')
        canvas.paste(Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8)).resize((512, 512)),
                     (x, y + 25))
    canvas.save(output / 'cases' / f'{stem}.png', compress_level=3)

    zooms = []
    if has_gt:
        targets = []
        for category, indexes in [('recovered_small', gained & small),
                                  ('lost_small', lost & small),
                                  ('missed_small', small - improved['used'])]:
            if indexes:
                index = min(indexes, key=lambda item: annotations[item]['area'])
                targets.append((category, index))
        # Choose a visibly imperfect overlapping mask; IoU alone does not prove
        # a boundary-only error, so report the overlap and show explicit contours.
        overlap_candidates = [index for index in range(len(annotations))
                              if .15 <= min(baseline['best_gt_ious'][index],
                                            improved['best_gt_ious'][index]) < .9]
        if overlap_candidates:
            index = min(overlap_candidates,
                        key=lambda item: min(baseline['best_gt_ious'][item], improved['best_gt_ious'][item]))
            targets.append(('boundary_overlap', index))
        for category, index in targets:
            mask = gt_masks[index]
            outlined = {}
            for kind in ('baseline', 'improved'):
                outlined[kind] = rgb.copy()
                outline(outlined[kind], mask, [40, 255, 70], 2)
                if predicted_masks[kind]:
                    best = max(range(len(predicted_masks[kind])), key=lambda item:
                               float(mask_utils.iou([evaluations[kind]['predictions'][item]['segmentation']],
                                                   [annotations[index]['segmentation']], [0])[0, 0]))
                    outline(outlined[kind], predicted_masks[kind][best], [255, 40, 220], 1)
            filename = f'{stem}_{category}.png'
            before, after = baseline['best_gt_ious'][index], improved['best_gt_ious'][index]
            save_zoom(output / 'cases' / filename, crop_box(annotations[index]['bbox'], raw.shape),
                      [rgb, gt_view, outlined['baseline'], outlined['improved']],
                      ['RGB', f'GT index {index}, area {annotations[index]["area"]}',
                       f'Baseline: best mask IoU={before:.3f}', f'Improved: best mask IoU={after:.3f}'],
                      category + ' | contour green=GT, magenta=prediction; IoU is mask overlap')
            zooms.append(dict(category=category, file='cases/' + filename, gt_index=index,
                              area=annotations[index]['area'], baseline_best_iou=before,
                              improved_best_iou=after))
        false_candidates = [(kind, item) for kind in ('improved', 'baseline')
                            for item in evaluations[kind]['false_predictions']]
        if false_candidates:
            kind, item = max(false_candidates, key=lambda pair: pair[1]['score'])
            filename = f'{stem}_false_positive.png'
            save_zoom(output / 'cases' / filename, crop_box(item['bbox'], raw.shape),
                      [rgb, gt_view, views['baseline'], views['improved']],
                      ['RGB', 'GT', BASELINE, IMPROVED],
                      f'Unmatched {kind} prediction | score={item["score"]:.3f}, '
                      f'best GT IoU={item["best_gt_mask_iou"]:.3f}; may be duplicate or inaccurate mask')
            zooms.append(dict(category='false_positive', file='cases/' + filename,
                              model=kind, **item))
    return dict(**counts, image='cases/' + stem + '.png', zooms=zooms,
                gt_best_mask_ious={kind: evaluation['best_gt_ious'] for kind, evaluation in evaluations.items()},
                matched_mask_ious={kind: evaluation['matched_ious'] for kind, evaluation in evaluations.items()},
                false_predictions={kind: evaluation['false_predictions'] if has_gt else None
                                   for kind, evaluation in evaluations.items()})


def write_outputs(records, output, sampling_note):
    with_gt = [record for record in records if record['has_gt']]
    totals = {}
    for kind in ('baseline', 'improved'):
        values = {metric: sum(record[kind + '_' + metric] for record in with_gt)
                  for metric in ('tp', 'fp', 'fn', 'small_hits')}
        values['gt'] = sum(record['gt'] for record in with_gt)
        values['small_gt'] = sum(record['small_gt'] for record in with_gt)
        values['precision'] = values['tp'] / max(1, values['tp'] + values['fp'])
        values['recall'] = values['tp'] / max(1, values['gt'])
        values['small_recall'] = values['small_hits'] / max(1, values['small_gt'])
        totals[kind] = values
    summary = dict(images=len(records), images_with_gt=len(with_gt),
                   sample_totals=totals if with_gt else None,
                   paired=({metric: sum(record[metric] for record in with_gt)
                            for metric in ('gained', 'lost', 'small_gained', 'small_lost')}
                           if with_gt else None),
                   sampling=sampling_note, score_threshold=.5, mask_iou_threshold=.5,
                   matching='Greedy by prediction score, one GT match per prediction and vice versa',
                   caveat='Selected examples and fixed-threshold matching are not COCO AP or an unbiased full-val estimate.',
                   labels=dict(baseline=BASELINE, improved=IMPROVED))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'cases.json').write_text(json.dumps(records, indent=2) + '\n')
    fields = ['image_id', 'sample_group', 'has_gt', 'gt', 'small_gt', 'baseline_tp', 'improved_tp',
              'baseline_fp', 'improved_fp', 'baseline_fn', 'improved_fn',
              'baseline_small_hits', 'improved_small_hits', 'gained', 'lost',
              'small_gained', 'small_lost', 'baseline_predictions', 'improved_predictions']
    with (output / 'paired_cases.csv').open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    if with_gt:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        positions = np.arange(3)
        for offset, kind, label in ((-.18, 'baseline', 'RGB-D baseline'),
                                    (.18, 'improved', 'Geometry RGB-D')):
            axes[0].bar(positions + offset,
                        [totals[kind][metric] for metric in ('precision', 'recall', 'small_recall')],
                        width=.36, label=label)
        axes[0].set(xticks=positions, xticklabels=['Precision', 'Recall', 'Small recall'], ylim=(0, 1),
                    title='Selected examples: score/IoU >= 0.5 (not AP)')
        axes[0].legend()
        axes[1].bar(['Gained', 'Lost', 'Gained small', 'Lost small'],
                    [summary['paired'][key] for key in ('gained', 'lost', 'small_gained', 'small_lost')],
                    color=['#16b8db', '#ed5555', '#16b8db', '#ed5555'])
        axes[1].set(title='One-to-one GT matching changes', ylabel='Instances')
        figure.tight_layout()
        figure.savefig(output / 'metric_comparison.png', dpi=160)
        plt.close(figure)
    cards = []
    options = []
    for index, record in enumerate(records):
        identifier = html.escape(str(record['image_id']))
        options.append(f'<option value="case-{index}">{identifier} — {html.escape(record["sample_group"])}</option>')
        description = (f'GT {record["gt"]}, small {record["small_gt"]}; '
                       f'baseline TP/FP/FN {record["baseline_tp"]}/{record["baseline_fp"]}/{record["baseline_fn"]}; '
                       f'improved {record["improved_tp"]}/{record["improved_fp"]}/{record["improved_fn"]}; '
                       f'small recovered/lost {record["small_gained"]}/{record["small_lost"]}'
                       if record['has_gt'] else 'GT not supplied: no TP/FP/FN or recall is calculated.')
        zooms = ''.join(f'<details><summary>{html.escape(zoom["category"])}</summary>'
                        f'<a href="{html.escape(zoom["file"])}"><img loading="lazy" src="{html.escape(zoom["file"])}" alt="{html.escape(zoom["category"])}"></a></details>'
                        for zoom in record['zooms'])
        cards.append(f'<article id="case-{index}"><h2>{identifier}</h2><p>{description}</p>'
                     f'<a href="{html.escape(record["image"])}"><img src="{html.escape(record["image"])}" alt="RGB-D comparison {identifier}"></a>{zooms}</article>')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RGB-D 前后对比 Demo</title>
<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1600px;margin:24px auto;padding:0 18px;background:#f3f5f6;color:#19212b}article,section{background:white;border-radius:10px;padding:16px;margin:18px 0}img{max-width:100%;height:auto}select,button{font:inherit;padding:8px;margin-right:10px}details{margin:12px 0}a{color:#12689a}small{color:#465565}</style>
<h1>Mask2Former RGB-D 改进前后对比 Demo</h1>
<p>改进前：四通道 Mask2Former RGB-D；改进后：局部几何与有效性门控双分支 RGB-D。每组同时展示 RGB、深度、真实标注及两种预测。</p>
<section><p>固定 score ≥ 0.5、mask IoU ≥ 0.5，按置信度贪心一对一匹配；最多100个预测。选例统计不是 COCO AP，也不是完整验证集无偏估计。</p>
<p>图中青色＝新增检出，红色＝丢失，绿色＝均检出，灰色＝均漏检；预测图紫红色＝未匹配预测。局部边界图绿色轮廓＝GT，紫红轮廓＝预测。</p>
<p>点击下拉框切换样本；点击图片查看原尺寸；展开局部图查看找回、漏检、误检与掩码重叠/边界情况。</p>
<label>样本 <select id="sample">OPTIONS</select></label><button id="all">显示全部</button>
<p><a href="paired_cases.csv">逐图统计 CSV</a> · <a href="summary.json">统计 JSON</a> · <a href="cases.json">匹配 IoU 与错误详情</a></p>
<p><small>SAMPLING</small></p></section>CHARTCARDS
<script>const select=document.getElementById('sample');const cards=[...document.querySelectorAll('article')];function show(){cards.forEach(c=>c.hidden=c.id!==select.value)}select.addEventListener('change',show);document.getElementById('all').addEventListener('click',()=>cards.forEach(c=>c.hidden=false));show();</script></html>'''
    chart = ('<section><h2>当前选例的固定阈值统计</h2><img src="metric_comparison.png" alt="Selected example statistics, not AP"></section>'
             if with_gt else '')
    document = document.replace('OPTIONS', ''.join(options)).replace('SAMPLING', html.escape(sampling_note))
    document = document.replace('CHARTCARDS', chart + ''.join(cards))
    for filename in ('index.html', 'gallery.html'):
        (output / filename).write_text(document)
    return summary
