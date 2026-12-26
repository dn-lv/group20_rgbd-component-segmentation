"""Extra local supervision for matched small masks; inference is unchanged.

The stock Hungarian matching and all stock decoder losses are retained. Only
the final decoder's *same* matching is reused for extra BCE/Dice losses, rather
than performing a second stochastic assignment. No weights or buffers are added.
"""
import torch
import torch.nn.functional as F
from mmcv.ops import point_sample

from mmdet.models.dense_heads import Mask2FormerHead
from mmdet.registry import MODELS
from mmdet.utils import reduce_mean


@MODELS.register_module()
class SmallMaskPointHead(Mask2FormerHead):
    """Mask2Former with final-layer local/boundary small-instance losses.

    ``small_area`` is measured in pixels of the actual, augmented target masks.
    Half the boundary points sample foreground boundary pixel centres; the other
    half sample their adjacent background pixel centres. Remaining points sample
    the expanded instance rectangle uniformly. The auxiliary loss is a biased,
    local objective by design, not an unbiased replacement for the stock loss.
    """

    def __init__(self, *args, small_area=1024, local_points=512,
                 boundary_points=256, local_margin=8,
                 local_bce_weight=0.5, local_dice_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        if small_area <= 1 or local_points < 1 or boundary_points < 2:
            raise ValueError('Need small_area > 1, local_points >= 1 and '
                             'boundary_points >= 2.')
        if local_margin < 1 or min(local_bce_weight, local_dice_weight) < 0:
            raise ValueError('Margin must be positive and weights nonnegative.')
        self.small_area = int(small_area)
        self.local_points = int(local_points)
        self.boundary_points = int(boundary_points)
        self.local_margin = int(local_margin)
        self.local_bce_weight = float(local_bce_weight)
        self.local_dice_weight = float(local_dice_weight)
        self._capture_local_targets = False
        self._local_targets = None

    def get_targets(self, *args, **kwargs):
        result = super().get_targets(*args, **kwargs)
        if self._capture_local_targets:
            # Parent loss_by_feat visits decoder layers in order. Overwriting
            # this reference leaves precisely the final layer's real matching.
            self._local_targets = (result[2], result[3])
        return result

    @torch.no_grad()
    def sample_local_points(self, targets):
        """Return normalized XY points for nonempty binary masks (N,H,W).

        Bounding boxes, foreground edges, and background neighbours are derived
        from target pixels, never from predictions. Sampling is vectorized over
        instances, without a Python loop or a device synchronization per mask.
        """
        targets = targets.bool()
        n, height, width = targets.shape
        device = targets.device
        if n == 0:
            return torch.empty((0, self.local_points + self.boundary_points, 2),
                               dtype=torch.float32, device=device)
        rows = targets.any(dim=2)
        cols = targets.any(dim=1)
        ys = torch.arange(height, device=device)[None]
        xs = torch.arange(width, device=device)[None]
        ymin = torch.where(rows, ys, height).amin(dim=1)
        ymax = torch.where(rows, ys, -1).amax(dim=1) + 1
        xmin = torch.where(cols, xs, width).amin(dim=1)
        xmax = torch.where(cols, xs, -1).amax(dim=1) + 1
        lower = torch.stack(((xmin - self.local_margin).clamp(min=0),
                             (ymin - self.local_margin).clamp(min=0)), dim=1)
        upper = torch.stack(((xmax + self.local_margin).clamp(max=width),
                             (ymax + self.local_margin).clamp(max=height)), dim=1)
        scale = torch.tensor([width, height], dtype=torch.float32, device=device)
        uniform = torch.rand((n, self.local_points, 2), device=device)
        uniform = (lower[:, None] + uniform *
                   (upper - lower)[:, None]) / scale

        # Each selected mask has fewer than small_area foreground pixels. This
        # neighbour check works on their coordinates rather than allocating a
        # full-resolution floating point morphology pyramid for every mask.
        pixels = targets.nonzero(as_tuple=False)  # instance, Y, X
        instance, py, px = pixels.unbind(dim=1)
        offsets_y = torch.tensor([-1, 1, 0, 0], device=device)
        offsets_x = torch.tensor([0, 0, -1, 1], device=device)
        neighbor_y = py[:, None] + offsets_y
        neighbor_x = px[:, None] + offsets_x
        inside = ((neighbor_y >= 0) & (neighbor_y < height) &
                  (neighbor_x >= 0) & (neighbor_x < width))
        neighbor_y = neighbor_y.clamp(0, height - 1)
        neighbor_x = neighbor_x.clamp(0, width - 1)
        neighbor_fg = targets[instance[:, None], neighbor_y, neighbor_x]
        background = inside & ~neighbor_fg
        has_background = background.any(dim=1)
        available_edges = torch.bincount(instance[has_background], minlength=n)
        # A foreground pixel touching the image border is not necessarily next
        # to any *in-image* background. Exclude such pixels unless the entire
        # target fills the image, in which case background is impossible.
        edge = has_background | ((available_edges[instance] == 0) &
                                 (~inside).any(dim=1))
        edge_pixels = pixels[edge]
        neighbor_choice = background.long().argmax(dim=1)[edge]
        edge_y = neighbor_y[edge].gather(1, neighbor_choice[:, None]).squeeze(1)
        edge_x = neighbor_x[edge].gather(1, neighbor_choice[:, None]).squeeze(1)
        # The rare degenerate full-image mask has no in-image background. It
        # still receives a valid edge point, never a fabricated background label.
        background_pixels = torch.stack((edge_x, edge_y), dim=1)
        foreground_pixels = edge_pixels[:, [2, 1]]
        counts = torch.bincount(edge_pixels[:, 0], minlength=n)
        starts = counts.cumsum(dim=0) - counts
        n_foreground = self.boundary_points // 2
        n_background = self.boundary_points - n_foreground
        choose = torch.rand((n, max(n_foreground, n_background)), device=device)
        choose = starts[:, None] + (choose * counts[:, None]).long()
        foreground = (foreground_pixels[choose[:, :n_foreground]] + 0.5) / scale
        background = (background_pixels[choose[:, :n_background]] + 0.5) / scale
        return torch.cat((uniform, foreground, background), dim=1)

    def local_small_losses(self, mask_preds, mask_targets):
        """Extra losses for matched mask predictions, before any downsampling."""
        # Keep gradient-connected zeros for empty GT or no selected small masks.
        zero = mask_preds.sum() * 0.0
        area = mask_targets.flatten(1).sum(dim=1)
        select = (area > 0) & (area < self.small_area)
        targets = mask_targets[select]
        predictions = mask_preds[select]
        # All ranks participate, including a rank with zero local small masks.
        count = reduce_mean(mask_preds.new_tensor([targets.shape[0]])).clamp_min(1)
        if targets.shape[0] == 0:
            return zero, zero
        with torch.no_grad():
            coords = self.sample_local_points(targets)
            point_targets = point_sample(
                targets[:, None].float(), coords).squeeze(1)
        point_preds = point_sample(predictions[:, None], coords).squeeze(1)
        bce = F.binary_cross_entropy_with_logits(
            point_preds, point_targets, reduction='sum') / (count * coords.shape[1])
        probs = point_preds.sigmoid()
        dice = (1.0 - (2 * (probs * point_targets).sum(dim=1) + 1.0) /
                (probs.sum(dim=1) + point_targets.sum(dim=1) + 1.0)).sum() / count
        return (bce.squeeze() * self.local_bce_weight,
                dice.squeeze() * self.local_dice_weight)

    def loss_by_feat(self, all_cls_scores, all_mask_preds,
                     batch_gt_instances, batch_img_metas):
        self._capture_local_targets = True
        self._local_targets = None
        try:
            losses = super().loss_by_feat(
                all_cls_scores, all_mask_preds, batch_gt_instances,
                batch_img_metas)
            targets_list, weights_list = self._local_targets
            targets = torch.cat(targets_list, dim=0)
            weights = torch.stack(weights_list, dim=0)
            # This is the same positive-query order as the stock mask losses.
            predictions = all_mask_preds[-1][weights > 0]
            bce, dice = self.local_small_losses(predictions, targets)
            losses['loss_small_local_bce'] = bce
            losses['loss_small_local_dice'] = dice
            return losses
        finally:
            self._capture_local_targets = False
            self._local_targets = None
