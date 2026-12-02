
import torch.nn as nn
import torch.nn.functional as F


class Resize(nn.Module):
    def __init__(self, resize_ratio: float, interpolation_method: str = "bilinear"):
        super().__init__()
        if resize_ratio <= 0:
            raise ValueError("resize_ratio must be greater than zero")
        if interpolation_method not in {"nearest", "nearest-exact", "bilinear", "bicubic", "area"}:
            raise ValueError(f"Unsupported interpolation method: {interpolation_method}")
        self.resize_ratio = resize_ratio
        self.interpolation_method = interpolation_method

    def _resize(self, image, size):
        options = {}
        if self.interpolation_method in {"bilinear", "bicubic"}:
            options["align_corners"] = False
        return F.interpolate(image, size=size, mode=self.interpolation_method, **options)

    def forward(self, noised_and_cover):
        original_size = noised_and_cover[0].shape[-2:]
        resized_size = tuple(max(1, round(dimension * self.resize_ratio)) for dimension in original_size)
        noised_and_cover[0] = self._resize(
            self._resize(noised_and_cover[0], resized_size), original_size
        )
        noised_and_cover[1] = self._resize(
            self._resize(noised_and_cover[1], resized_size), original_size
        )
        return noised_and_cover
