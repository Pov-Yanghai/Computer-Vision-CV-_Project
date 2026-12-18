from .normalization import normalize_text


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def cer(reference, hypothesis):
    a, b = list(normalize_text(reference)), list(normalize_text(hypothesis))
    return edit_distance(a, b) / max(1, len(a))


def wer(reference, hypothesis):
    a, b = normalize_text(reference).split(), normalize_text(hypothesis).split()
    return edit_distance(a, b) / max(1, len(a))

