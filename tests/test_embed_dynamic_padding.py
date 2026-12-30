"""embed_dataset() must pad to the batch's longest sequence by default.

Padding every batch to max_len wastes most of the forward pass on short proteins:
3.2x on ESM-C 600M, for embeddings that agree to 1.5e-7. Only the legacy ESM++
signature accepts ``padding``, so the argument must not be passed to a model
whose embed_dataset() would reject it.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protein_benchmark_suite import embed_sequences

SEQS = ["MKTAYIAKQRQ", "GSHM", "MKTAYIAKQRQISFVKSHFSRQLEER"]


class _LegacyEmbedder:
    """Minimal stand-in for ESM++: records the kwargs embed_dataset received."""

    tokenizer = None

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def embed_dataset(
        self,
        sequences,
        batch_size=None,
        max_len=None,
        full_embeddings=None,
        embed_dtype=None,
        pooling_types=None,
        save=None,
        save_path=None,
        tokenizer=None,
        padding=None,
    ):
        self.calls.append({"padding": padding})
        import torch

        return {s: torch.zeros(4) for s in sequences}


class _NoPaddingEmbedder(_LegacyEmbedder):
    """A legacy signature without ``padding``; passing it would raise TypeError."""

    def embed_dataset(
        self,
        sequences,
        batch_size=None,
        max_len=None,
        full_embeddings=None,
        embed_dtype=None,
        pooling_types=None,
        save=None,
        save_path=None,
        tokenizer=None,
    ):
        self.calls.append({"padding": "absent"})
        import torch

        return {s: torch.zeros(4) for s in sequences}


def _embed(model, **kwargs) -> np.ndarray:
    return embed_sequences(
        model_obj=(None, model), is_sbert=False, sequences=SEQS, device="cpu", **kwargs
    )


def test_padding_defaults_to_longest() -> None:
    model = _LegacyEmbedder()
    _embed(model)
    assert model.calls == [{"padding": "longest"}]


def test_padding_is_overridable() -> None:
    model = _LegacyEmbedder()
    _embed(model, embed_padding="max_length")
    assert model.calls == [{"padding": "max_length"}]


def test_padding_not_passed_to_a_signature_without_it() -> None:
    model = _NoPaddingEmbedder()
    _embed(model)
    assert model.calls == [{"padding": "absent"}]
