"""Rank Mask2Former instance candidates by their final exported score.

The stock head truncates by classification confidence before multiplying by
mask quality. This parameter-free variant computes that same product for every
query/class pair first. Binary masks and their confidence formula are unchanged.
"""
import torch
from torch.nn import functional as F
from mmengine.structures import InstanceData

from mmdet.models.seg_heads.panoptic_fusion_heads import MaskFormerFusionHead
from mmdet.registry import MODELS
from mmdet.structures.mask import mask2bbox


@MODELS.register_module()
class QualityRankMaskFormerFusionHead(MaskFormerFusionHead):
    """Select instance candidates after incorporating their mask confidence.

    Uses exactly the existing head's parameters and state dictionary. Stuff
    classes do not consume the instance quota. In multi-class models, each
    query/thing-class pair remains a separate candidate, as in the stock head.
    Mask confidence is evaluated in chunks to avoid materializing sigmoid and
    float-mask copies for every full-resolution query simultaneously.
    """

    def instance_postprocess(self, mask_cls, mask_pred):
        if mask_cls.ndim != 2 or mask_pred.ndim != 3:
            raise ValueError('Expected query/class logits and query/H/W masks')
        if (mask_cls.shape[0] != mask_pred.shape[0]
                or mask_cls.shape[1] != self.num_classes + 1):
            raise ValueError('Mask/class dimensions do not match this head')
        max_per_image = int(self.test_cfg.get('max_per_image', 100))
        if max_per_image < 0:
            raise ValueError('max_per_image must be nonnegative')
        num_queries = mask_cls.shape[0]
        num_candidates = num_queries * self.num_things_classes
        count = min(max_per_image, num_candidates)

        if count:
            class_scores = F.softmax(mask_cls, dim=-1)[:, :self.num_things_classes]
            quality_chunks = []
            for begin in range(0, num_queries, 16):
                logits = mask_pred[begin:begin + 16]
                binary = (logits > 0).float()
                quality = (logits.sigmoid() * binary).flatten(1).sum(1) / (
                    binary.flatten(1).sum(1) + 1e-6)
                quality_chunks.append(quality)
            quality = torch.cat(quality_chunks)
            candidate_scores = class_scores * quality[:, None]
            scores, indices = candidate_scores.flatten().topk(count, sorted=True)
            query_indices = indices // self.num_things_classes
            labels = indices % self.num_things_classes
            masks = mask_pred[query_indices] > 0
        else:
            # Keep all result fields, their shapes, and their devices compatible
            # with the inherited predict() and the project's CSV exporter.
            scores = mask_cls.new_empty((0,))
            labels = torch.empty((0,), dtype=torch.long, device=mask_cls.device)
            masks = torch.empty((0, *mask_pred.shape[-2:]), dtype=torch.bool,
                                device=mask_pred.device)

        results = InstanceData()
        results.bboxes = mask2bbox(masks)
        results.labels = labels
        results.scores = scores
        results.masks = masks
        return results
