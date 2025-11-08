from monai.transforms import (
    Compose,
    LoadImaged,
    Resized,
    MapTransform,
    ToNumpyd,
    ToTensord,
    ScaleIntensityd,
    SpatialPad, 
    CenterSpatialCropd,
    RandAdjustContrastd,
    RandRotated,
    RandFlipd,
    ToTensord
    )

import numpy as np
import cv2
import torch
from monai.transforms import MapTransform
from sklearn.cluster import KMeans
from skimage.color import rgb2gray
import numpy as np
import random
import cv2
from monai.transforms import MapTransform

class RandCircularMaskd(MapTransform):
    def __init__(self, keys, radius=125, probability=0.5, output_key=None, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.radius = radius
        self.probability = probability
        self.output_key = output_key

    def apply_circular_mask(self, image, radius):
        h, w = image.shape[1:]  # Height and width of the image
        center = (w // 2, h // 2)  # Center of the image

        # Create a circular mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, center, radius, 1, thickness=-1)

        # Apply the mask to each channel
        masked_image = image * mask[np.newaxis, :, :]
        return masked_image

    def __call__(self, data):
        for key in self.key_iterator(data):
            if random.random() < self.probability:
                if self.output_key is None:
                    self.output_key = key
                data[self.output_key] = self.apply_circular_mask(data[key], self.radius)
        return data


transforms = Compose([
    LoadImaged(keys=['image'], ensure_channel_first=True),
    ScaleIntensityd(keys=['image']),
    # CenterSpatialCropd(keys=['image'], roi_size=(256, 256)),
    Resized(keys=["image"],spatial_size=(224,224)),
    # RandAdjustContrastd(keys=['image'],prob=0.5, gamma=(0.5, 2)),
    RandRotated(keys=['image'],prob=0.5,range_x=[0.3]),
    RandFlipd(keys=['image'],prob=0.5),
    # RandCircularMaskd(keys=['image'],probability=0.3),
    ToTensord(keys=['image']),

])
transforms_val = Compose([
    LoadImaged(keys=['image'], ensure_channel_first=True),
    ScaleIntensityd(keys=['image']),
    Resized(keys=["image"],spatial_size=(224,224)),
    ToTensord(keys=['image']),
])

