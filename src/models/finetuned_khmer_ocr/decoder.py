"""Greedy CTC decoding."""
import torch


def greedy_ctc_decode(sample_log_probs: torch.Tensor, tokenizer) -> str:
    """sample_log_probs: (time_steps, num_classes) for ONE sample."""
    predicted = sample_log_probs.argmax(dim=-1).tolist()
    decoded, previous = [], None
    for class_id in predicted:
        if class_id != previous and class_id != tokenizer.blank_index:
            decoded.append(tokenizer.charset[class_id - 1])
        previous = class_id
    return "".join(decoded)
