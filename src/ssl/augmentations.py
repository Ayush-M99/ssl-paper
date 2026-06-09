"""
BYOL two-view augmentation pipeline (Grill et al., 2020).

Applies asymmetric augmentations across the two views:
    view 1: standard BYOL aug (no Solarize)
    view 2: BYOL aug with Solarize p=0.2 and stronger blur

Returns a callable that produces (view_1, view_2) tensors from a PIL image.
"""

import random

from PIL import ImageFilter, ImageOps
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class GaussianBlur:
    """Gaussian blur with random sigma, applied with given probability."""

    def __init__(self, p: float = 0.5, sigma=(0.1, 2.0)):
        self.p = p
        self.sigma = sigma

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        s = random.uniform(*self.sigma)
        return img.filter(ImageFilter.GaussianBlur(radius=s))


class Solarize:
    """PIL solarize applied with given probability."""

    def __init__(self, p: float = 0.2, threshold: int = 128):
        self.p = p
        self.threshold = threshold

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        return ImageOps.solarize(img, threshold=self.threshold)


def _byol_view(image_size: int, blur_p: float, solarize_p: float):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply(
            [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8,
        ),
        transforms.RandomGrayscale(p=0.2),
        GaussianBlur(p=blur_p),
        Solarize(p=solarize_p),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class BYOLTwoView:
    """
    Returns (view1, view2) of the same input image.

    Asymmetric augmentation per BYOL paper §B.4:
        view 1: blur p=1.0, solarize p=0.0
        view 2: blur p=0.1, solarize p=0.2
    """

    def __init__(self, image_size: int = 224):
        self.t1 = _byol_view(image_size, blur_p=1.0, solarize_p=0.0)
        self.t2 = _byol_view(image_size, blur_p=0.1, solarize_p=0.2)

    def __call__(self, img):
        return self.t1(img), self.t2(img)


def standard_eval_transform(image_size: int = 224):
    """Eval-time transform for linear probe (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
