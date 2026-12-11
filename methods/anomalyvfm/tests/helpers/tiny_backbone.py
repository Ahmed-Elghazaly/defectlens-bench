"""A tiny stand-in for AnomalyVFM's backbone wrapper, used by the CPU drivers run_train_cpu.py and run_test_cpu.py.

It has the interface train.py/test.py use (feature_dim, patch_size, get_img_transform, add_peft, forward ->
(summary, tokens)), draws its adapter init from the CPU RNG like PEFT does, and has no dropout, so CPU runs are
bit-for-bit repeatable.
"""

import torch
import torch.nn as nn
import torchvision.transforms as T


class TinyBackbone(nn.Module):
    feature_dim = 128  # the decoder's GroupNorm(32) needs 128 channels for 2 upsampling blocks (128 -> 64 -> 32)
    patch_size = 4

    def __init__(self, height):
        super().__init__()
        self.H = height
        self.embed = nn.Conv2d(3, self.feature_dim, self.patch_size, self.patch_size)

    def get_img_transform(self):
        return T.Compose([T.Resize((self.H, self.H)), T.ToTensor()])

    def add_peft(self, r=64, peft_type="lora"):
        self.adapter = nn.Linear(self.feature_dim, self.feature_dim)  # created after freezing: trainable
        nn.init.normal_(self.adapter.weight, std=0.01)

    def forward(self, x):
        tokens = self.embed(x).flatten(2).transpose(1, 2)
        tokens = tokens + self.adapter(tokens)
        summary = tokens.mean(1)
        return torch.cat([summary, summary, summary], 1), tokens  # RADIO's predictor takes 3 summary tokens


class TinyFeatureExtractor:
    def __init__(self, model_name, height=768, use_local=False):
        self.model = TinyBackbone(height)
