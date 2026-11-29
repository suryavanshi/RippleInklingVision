"""Serializable Inkling2 still-image preprocessing with explicit budgets."""
import math

import numpy as np
from PIL import Image
import torch
from transformers import BaseImageProcessor
from transformers.image_processing_base import BatchFeature
from transformers.image_transforms import to_pil_image


class RippleVisionImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values", "grid_thws"]

    def __init__(self, patch_size=20, merge_kernel_size=2, max_image_tokens=1024,
                 max_long_side=1280, image_mean=None, image_std=None,
                 padding_value=-1,alpha_checkerboard=True,**kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.merge_kernel_size = merge_kernel_size
        self.max_image_tokens = max_image_tokens
        self.max_long_side = max_long_side
        self.image_mean = image_mean or [.5, .5, .5]
        self.image_std = image_std or [.5, .5, .5]
        self.padding_value=padding_value
        self.alpha_checkerboard=alpha_checkerboard

    def preprocess(self, images, return_tensors="pt", max_image_tokens=None, max_long_side=None, **kwargs):
        if return_tensors != "pt":
            raise ValueError("RippleVision currently supports return_tensors='pt'")
        images = images if isinstance(images, (list, tuple)) else [images]
        budget = max_image_tokens or self.max_image_tokens
        side = max_long_side or self.max_long_side
        if budget < 1 or side < self.patch_size * self.merge_kernel_size:
            raise ValueError("Invalid image token or side budget")
        patches, grids = [], []
        for image in images:
            image = image if isinstance(image, Image.Image) else to_pil_image(image)
            if self.alpha_checkerboard and (image.mode in ('RGBA','LA') or 'transparency' in image.info):
                rgba=np.asarray(image.convert('RGBA')).astype(np.int32)
                height,width=rgba.shape[:2]
                background=np.where((np.arange(height)[:,None]//8+np.arange(width)[None,:]//8)%2==0,204,153)
                alpha=rgba[:,:,3:4]
                rgb=(rgba[:,:,:3]*alpha+background[:,:,None]*(255-alpha)+127)//255
                image=Image.fromarray(rgb.astype(np.uint8),'RGB')
            else:image=image.convert('RGB')
            width, height = image.size
            patch, merge = self.patch_size, self.merge_kernel_size
            scale = min(1., math.sqrt(budget * merge ** 2 /
                (max(1., width // patch) * max(1., height // patch))), side / width, side / height)
            w, h = max(1, int(width * scale)), max(1, int(height * scale))
            factor = patch * merge
            # Padding is included in the token budget, including extreme aspect ratios.
            while math.ceil(w / factor) * math.ceil(h / factor) > budget:
                if w >= h and w > factor:
                    w = (math.ceil(w / factor) - 1) * factor
                    h = max(1, min(h, round(w * height / width)))
                elif h > factor:
                    h = (math.ceil(h / factor) - 1) * factor
                    w = max(1, min(w, round(h * width / height)))
                else:
                    raise ValueError("Image cannot fit the requested token budget")
            raw=np.asarray(image.resize((w,h),Image.Resampling.BICUBIC))
            if self.padding_value<0:raw=raw.astype(np.float32)
            raw = np.pad(raw,((0, (-h) % factor), (0, (-w) % factor), (0, 0)),
                         constant_values=self.padding_value)
            pixels = (raw / 255.).astype(np.float32)
            pixels -= np.asarray(self.image_mean)
            pixels *= 1 / np.asarray(self.image_std)
            pixels = torch.from_numpy(pixels).permute(2, 0, 1)
            gh, gw = raw.shape[0] // patch, raw.shape[1] // patch
            patches.append(pixels.reshape(3, gh, patch, gw, patch).permute(1, 3, 0, 2, 4).reshape(-1, 3, patch, patch))
            grids.append([1, gh, gw])
        if not patches:
            raise ValueError("images must not be empty")
        return BatchFeature({"pixel_values": torch.cat(patches), "grid_thws": torch.tensor(grids)})


RippleVisionImageProcessor.register_for_auto_class()
