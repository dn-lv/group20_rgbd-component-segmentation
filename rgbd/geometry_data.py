"""Five-channel RGB/depth/validity data path; geometry is computed after augmentation."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from mmcv.transforms import BaseTransform
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.registry import MODELS, TRANSFORMS


@MODELS.register_module()
class GeometryRGBDDataPreprocessor(DetDataPreprocessor):
    def __init__(self, mean, std, **kwargs):
        if len(mean) != 5 or len(std) != 5 or any(v <= 0 for v in std):
            raise ValueError('Expected RGB + standardized depth + validity normalization')
        if kwargs.get('bgr_to_rgb') or kwargs.get('rgb_to_bgr'):
            raise ValueError('Loader already outputs RGB; channel conversion is forbidden')
        super().__init__(mean=None, std=None, **kwargs)
        self.register_buffer('mean', torch.tensor(mean).view(5,1,1), persistent=False)
        self.register_buffer('std', torch.tensor(std).view(5,1,1), persistent=False)
        self._enable_normalize = True


@TRANSFORMS.register_module()
class LoadGeometryRGBDImage(BaseTransform):
    def __init__(self, stats_file, data_root, test_metadata=None):
        self.stats = json.loads(Path(stats_file).read_text())
        self.data_root = Path(data_root)
        self.test_metadata = test_metadata
        self.lookup = None

    def transform(self, results):
        path = Path(results['img_path'])
        if 'depth_path' not in results:
            if self.lookup is None:
                if not self.test_metadata:
                    raise ValueError('Depth metadata missing')
                images = json.loads(Path(self.test_metadata).read_text())['images']
                self.lookup = {Path(im['file_name']).name: im for im in images}
                if len(self.lookup) != len(images):
                    raise ValueError('Ambiguous test filenames')
            im = self.lookup[path.name]
            results.update(depth_path=str(self.data_root / im['depth_file_name']),
                           depth_scale_m=im['depth_scale_m'], depth_invalid_code=im['depth_invalid_code'])
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        with Image.open(results['depth_path']) as source:
            raw = np.asarray(source)
        if raw.shape != bgr.shape[:2]:
            raise ValueError('RGB/depth alignment mismatch')
        valid = raw != results['depth_invalid_code']
        meters = raw.astype(np.float32) * results['depth_scale_m']
        low, high = self.stats['clip_m']
        depth = (np.clip(meters, low, high) - self.stats['mean_m']) / self.stats['std_m']
        depth[~valid] = 0
        if not np.isfinite(depth).all():
            raise ValueError('Nonfinite metric depth')
        rgb = bgr[:,:,::-1].astype(np.float32)
        results['img'] = np.concatenate([rgb, depth[:,:,None], valid[:,:,None].astype(np.float32)], axis=2)
        results['img_shape'] = results['ori_shape'] = raw.shape
        return results


@TRANSFORMS.register_module()
class FinalizeRGBDValidity(BaseTransform):
    """Remove depth bleed near invalid pixels after resize, crop and flip."""
    def transform(self, results):
        img = results['img']
        if img.shape[2] != 5:
            raise ValueError('Expected five-channel geometry input')
        valid = img[:,:,4] >= .999
        img[:,:,4] = valid.astype(np.float32)
        img[:,:,3][~valid] = 0
        return results
