"""Target-centered crop using MMDetection's synchronized mask/box crop."""
import numpy as np
from mmdet.datasets.transforms import RandomCrop
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SmallTargetCrop(RandomCrop):
    def __init__(self, probability=.5, sizes=(512, 640, 768)):
        super().__init__(crop_size=(512, 512), recompute_bbox=True,
                         allow_negative_crop=False)
        self.probability = probability
        self.sizes = sizes

    def _rand_offset(self, margin):
        return self.offset

    def transform(self, results):
        if np.random.random() >= self.probability:
            return results
        boxes = results['gt_bboxes']
        boxes = boxes.tensor.cpu().numpy() if hasattr(boxes, 'tensor') else boxes
        if not len(boxes):
            return results
        areas = results['gt_masks'].areas
        candidates = np.flatnonzero((areas > 0) & (areas < 1024))
        if not len(candidates):
            candidates = np.arange(len(boxes))
        box = boxes[np.random.choice(candidates)]
        size = int(np.random.choice(self.sizes))
        h, w = results['img'].shape[:2]
        self.crop_size = (min(size, h), min(size, w))
        cy, cx = (box[1]+box[3])/2, (box[0]+box[2])/2
        jitter = np.random.uniform(-.15, .15, 2) * size
        self.offset = (int(np.clip(cy-size/2+jitter[0], 0, max(0,h-size))),
                       int(np.clip(cx-size/2+jitter[1], 0, max(0,w-size))))
        # Keep clipped visible masks as supervision; never label them background.
        return super().transform(results)
