"""Warm up new depth modules for one epoch while retaining pretrained RGB features."""
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmdet.registry import HOOKS


@HOOKS.register_module()
class GeometryWarmupHook(Hook):
    priority = 'NORMAL'
    def __init__(self, freeze_rgb_epochs=1):
        if not isinstance(freeze_rgb_epochs, int) or freeze_rgb_epochs < 0:
            raise ValueError('freeze_rgb_epochs must be a nonnegative integer')
        self.freeze_rgb_epochs = freeze_rgb_epochs
        self._original_rgb_trainable = None

    def before_train_epoch(self, runner):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        frozen = runner.epoch < self.freeze_rgb_epochs
        if self._original_rgb_trainable is None:
            # Preserve pretrained BN affine parameters and any configured frozen
            # stages. In particular, norm_eval alone does not disable gradients.
            self._original_rgb_trainable = {
                name: parameter.requires_grad
                for name, parameter in model.backbone.named_parameters()
                if not name.startswith(('depth_', 'fusion_'))}
        count = 0
        trainable = 0
        for name, parameter in model.backbone.named_parameters():
            if not name.startswith(('depth_', 'fusion_')):
                enable = self._original_rgb_trainable[name] and not frozen
                parameter.requires_grad_(enable)
                if not enable:
                    parameter.grad = None
                count += parameter.numel()
                trainable += parameter.numel() if enable else 0
        runner.logger.info(f'Geometry warmup epoch {runner.epoch+1}: RGB backbone frozen={frozen}; '
                           f'{trainable}/{count} RGB params trainable; depth/fusion trainable. '
                           'Original normalization/freeze flags retained; optimizer retains all groups.')

    def after_train_epoch(self, runner):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        scales = getattr(model.backbone, 'fusion_scales', None)
        if scales is not None:
            runner.logger.info('Geometry fusion raw scales: ' + str(scales.detach().cpu().tolist()))
