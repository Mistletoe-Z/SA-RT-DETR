"""Backbone-free RT-DETR expert."""

import torch.nn as nn

__all__ = ["RTDETRExpert"]


class RTDETRExpert(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, features, targets=None):
        return self.decoder(self.encoder(features), targets)
