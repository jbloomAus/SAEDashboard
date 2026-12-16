"""Keeping model activations on the GPU between feature batches: reused without recomputing, budget respected."""

from pathlib import Path

import pytest
import torch
from jaxtyping import Int
from sae_lens import SAE
from torch import Tensor
from transformer_lens import HookedTransformer

from sae_dashboard import feature_data_generator
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import FeatureDataGeneratorFactory, SaeVisRunner

N_FEATURES = 32


def _run(
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tokens: Tensor,
    cache_dir: Path,
    device: str,
    activation_cache_gpu_gb: float,
) -> str:
    cfg = SaeVisConfig(
        hook_point="blocks.2.hook_resid_pre",
        features=list(range(N_FEATURES)),
        minibatch_size_features=N_FEATURES
        // 2,  # two feature batches, so the cache is reused
        minibatch_size_tokens=2,
        device=device,
        dtype="float32",
        cache_dir=cache_dir,
        activation_cache_gpu_gb=activation_cache_gpu_gb,
    )
    data = SaeVisRunner(cfg).run(encoder=autoencoder, model=model, tokens=tokens)  # type: ignore
    out = cache_dir / "data.json"
    data.save_json(out)
    return out.read_text()


def test_no_device_cache_without_budget_or_on_cpu(
    tokens: Int[Tensor, "batch seq"],
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tmp_path: Path,
):
    feature_data_generator.clear_device_activation_cache()
    _run(model, autoencoder, tokens, tmp_path, "cpu", activation_cache_gpu_gb=1.0)
    assert feature_data_generator._device_activation_cache == {}
    # Activations went to the disk cache as before
    assert list(tmp_path.glob("model_activations_*.pt"))


def _generator(
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tokens: Tensor,
    cache_dir: Path,
    activation_cache_gpu_gb: float,
) -> feature_data_generator.FeatureDataGenerator:
    cfg = SaeVisConfig(
        hook_point="blocks.2.hook_resid_pre",
        features=list(range(N_FEATURES)),
        minibatch_size_features=N_FEATURES,
        minibatch_size_tokens=1,
        device="cuda",
        dtype="float32",
        cache_dir=cache_dir,
        activation_cache_gpu_gb=activation_cache_gpu_gb,
    )
    return FeatureDataGeneratorFactory.create(cfg, model, autoencoder, tokens)  # type: ignore


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("budget_gb", [1.0, 1e-9])
def test_device_cache_reuses_activations(
    tokens: Int[Tensor, "batch seq"],
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tmp_path: Path,
    budget_gb: float,
):
    model = model.to("cuda")  # type: ignore
    autoencoder = autoencoder.to("cuda")  # type: ignore
    feature_data_generator.clear_device_activation_cache()
    try:
        first = _generator(model, autoencoder, tokens, tmp_path, budget_gb)
        n_forward = 0
        forward = first.model.forward

        def counting_forward(*args, **kwargs):  # type: ignore
            nonlocal n_forward
            n_forward += 1
            return forward(*args, **kwargs)

        first.model.forward = counting_forward  # type: ignore
        computed = [
            first.get_model_acts(i, minibatch)
            for i, minibatch in enumerate(first.token_minibatches)
        ]
        n_minibatches = len(first.token_minibatches)
        assert n_forward == n_minibatches

        # The next feature batch builds a new generator, as SaeVisRunner does
        second = _generator(model, autoencoder, tokens, tmp_path, budget_gb)
        second.model.forward = counting_forward  # type: ignore
        reused = [
            second.get_model_acts(i, minibatch)
            for i, minibatch in enumerate(second.token_minibatches)
        ]
        assert n_forward == n_minibatches  # no new forward passes either way

        disk_files = list(tmp_path.glob("model_activations_*.pt"))
        if budget_gb >= 1:
            # Kept on the GPU (the very tensors computed), never written to disk
            assert not disk_files
            assert len(feature_data_generator._device_activation_cache) == n_minibatches
            for a, b in zip(computed, reused):
                assert a.keys() == b.keys()
                assert all(b[k] is a[k] for k in a)
        else:
            # Over budget: falls back to the disk cache, with the same values
            assert len(disk_files) == n_minibatches
            assert feature_data_generator._device_activation_cache == {}
            for a, b in zip(computed, reused):
                assert a.keys() == b.keys()
                assert all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
    finally:
        feature_data_generator.clear_device_activation_cache()
    assert feature_data_generator._device_activation_cache_bytes == 0
