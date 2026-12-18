import torch

from src.data.preprocessing import normalize_text, pad_images
from src.evaluation.metrics import cer, wer
from src.models.sar import SAR
from src.models.sar.attention import AdditiveAttention2D
from src.models.sar.tokenizer import Tokenizer


def test_unicode_and_metrics():
    assert normalize_text("  ក​   ខ ") == "ក ខ"
    assert cer("abc", "abc") == 0
    assert wer("one two", "one") == 0.5


def test_tokenizer_roundtrip():
    tok = Tokenizer.build(["ខ្មែរ test"])
    assert tok.decode(tok.encode("ខ្មែរ test")) == "ខ្មែរ test"


def test_padding_and_attention():
    batch, widths = pad_images([torch.ones(1, 16, 20), torch.ones(1, 16, 30)])
    assert batch.shape == (2, 1, 16, 30) and widths.tolist() == [20, 30]
    features = torch.randn(2, 4, 5, 8); hidden = torch.randn(2, 6)
    _, alpha = AdditiveAttention2D(8, 6)(features, hidden)
    assert torch.allclose(alpha.sum((1, 2)), torch.ones(2))


def test_model_forward_and_backward():
    model = SAR(12, encoder_channels=16, embedding_dim=8, hidden_dim=8)
    images = torch.randn(2, 1, 32, 64); labels = torch.tensor([[1,4,2],[1,5,2]])
    logits, maps = model(images, labels)
    assert logits.shape == (2, 2, 12)
    assert maps.shape[0:2] == (2, 2)
    logits.sum().backward()

