import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from mmcv.transforms import BaseTransform
from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS, TRANSFORMS
from mmdet.registry import MODELS
from mmdet.models.data_preprocessors import DetDataPreprocessor
import torch

@MODELS.register_module()
class RGBDDataPreprocessor(DetDataPreprocessor):
    """Normalize four channels without the stock 1/3-channel constructor restriction."""
    def __init__(self, mean, std, **kwargs):
        if len(mean) != 4 or len(std) != 4 or any(s <= 0 for s in std):
            raise ValueError('Expected four valid normalization channels')
        if kwargs.get('bgr_to_rgb') or kwargs.get('rgb_to_bgr'):
            raise ValueError('RGB-D loader already outputs RGB; channel conversion would drop D')
        super().__init__(mean=None, std=None, **kwargs)
        self.register_buffer('mean', torch.tensor(mean).view(4,1,1), persistent=False)
        self.register_buffer('std', torch.tensor(std).view(4,1,1), persistent=False)
        self._enable_normalize = True

@DATASETS.register_module()
class RGBDCocoDataset(CocoDataset):
    def parse_data_info(self, raw_data_info):
        result = super().parse_data_info(raw_data_info)
        im = raw_data_info['raw_img_info']
        result.update(depth_path=str(Path(self.data_root) / im['depth_file_name']),
                      depth_scale_m=im['depth_scale_m'], depth_invalid_code=im['depth_invalid_code'])
        return result

@TRANSFORMS.register_module()
class LoadRGBDImage(BaseTransform):
    def __init__(self, stats_file, test_metadata=None):
        self.stats = json.loads(Path(stats_file).read_text())
        self.test_metadata = test_metadata
        self.lookup = None

    def transform(self, results):
        path = Path(results['img_path'])
        if 'depth_path' not in results:
            if self.lookup is None:
                if self.test_metadata is None:
                    raise ValueError('Depth metadata must be supplied for every image')
                images = json.loads(Path(self.test_metadata).read_text())['images']
                self.lookup = {Path(im['file_name']).name: im for im in images}
                if len(self.lookup) != len(images):
                    raise ValueError('Ambiguous test filenames')
            im = self.lookup[path.name]
            results.update(depth_path=str(path.parents[2] / im['depth_file_name']),
                           depth_scale_m=im['depth_scale_m'], depth_invalid_code=im['depth_invalid_code'])
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = bgr[:, :, ::-1].astype(np.float32)
        raw = np.asarray(Image.open(results['depth_path']))
        if raw.shape != rgb.shape[:2]:
            raise ValueError('RGB/depth size mismatch')
        valid = (raw != results['depth_invalid_code'])
        depth_m = raw.astype(np.float32) * results['depth_scale_m']
        low, high = self.stats['clip_m']
        normalized = (np.clip(depth_m, low, high)-self.stats['mean_m']) / self.stats['std_m']
        normalized[~valid] = 0.0  # neutral (mean-depth) value after normalization
        if not np.isfinite(normalized).all():
            raise ValueError('Non-finite depth')
        results['img'] = np.concatenate([rgb, normalized[..., None]], axis=2)
        results['img_shape'] = rgb.shape[:2]
        results['ori_shape'] = rgb.shape[:2]
        return results
