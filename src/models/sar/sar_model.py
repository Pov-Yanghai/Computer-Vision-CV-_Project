
import torch
import torch.nn as nn

from .encoder import VisualEncoder
from .decoder import SARDecoder


class SAR(nn.Module):
    """Show, Attend and Read with pretrained visual encoder."""

    def __init__(
        self,
        vocab_size: int,
        encoder_channels: int = 256,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        pad_id: int = 0,
        sos_id: int = 1,
        eos_id: int = 2,
        max_decode_length: int = 256,
        pretrained: bool = False,
    ):
        super().__init__()

        self.encoder = VisualEncoder(
            out_channels=encoder_channels,
            pretrained=pretrained,
        )

        self.decoder = SARDecoder(
            vocab_size,
            encoder_channels,
            embedding_dim,
            hidden_dim,
            pad_id,
            sos_id,
        )

        self.eos_id = eos_id
        self.max_decode_length = max_decode_length

    def forward(
        self,
        images,
        targets=None,
        max_length=256,
        teacher_forcing_ratio=1.0,
    ):
        features = self.encoder(images)

        return self.decoder(
            features,
            targets,
            max_length,
            teacher_forcing_ratio,
        )

    @torch.inference_mode()
    def predict(self, images, max_length=None):
        self.eval()

        features = self.encoder(images)

        return self.decoder.generate(
            features,
            self.eos_id,
            max_length or self.max_decode_length,
        )
