"""Training augmentation applied only to RGB, preserving aligned depth/validity."""
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RGBOnlyColorJitter(BaseTransform):
    def __init__(self, probability=.5, brightness=.1, contrast=.1, saturation=.1):
        self.probability = probability
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def transform(self, results):
        if np.random.random() >= self.probability:
            return results
        image = results['img'].copy()
        rgb = image[:, :, :3].astype(np.float32)
        rgb *= np.random.uniform(1-self.brightness,1+self.brightness)
        mean = rgb.mean(axis=(0,1),keepdims=True)
        rgb = (rgb-mean)*np.random.uniform(1-self.contrast,1+self.contrast)+mean
        gray = (rgb*np.array([.299,.587,.114],dtype=np.float32)).sum(-1,keepdims=True)
        rgb = (rgb-gray)*np.random.uniform(1-self.saturation,1+self.saturation)+gray
        image[:, :, :3] = np.clip(rgb,0,255)
        results['img'] = image
        return results
