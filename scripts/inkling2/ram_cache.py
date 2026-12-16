"""Keep the cached hook activations in RAM across feature batches.

FeatureDataGenerator re-reads every model_activations_{i}.pt from disk for each
feature batch. For 24576x256 prompts at d_model 2304 that is 56 GB (fp32) per
batch, and the disk read dominates batch time. The hook activations were
captured in bf16, so holding them as bf16 in RAM (28 GB) is lossless and lets
every batch after the first skip the disk.
"""

from typing import Dict, Optional

import torch

from sae_dashboard.feature_data_generator import FeatureDataGenerator

_RAM: Dict[tuple[str, int], Dict[str, torch.Tensor]] = {}


def install(
    out_dtype: torch.dtype = torch.float32, device: str | torch.device = "cuda"
) -> None:
    """Patch FeatureDataGenerator.get_model_acts. Acts are returned on `device`
    in `out_dtype`; converting there rather than on the CPU keeps the copy small."""
    orig = FeatureDataGenerator.get_model_acts

    def get_model_acts(
        self: FeatureDataGenerator,
        minibatch_index: int,
        minibatch_tokens: torch.Tensor,
        use_cache: bool = True,
    ) -> Dict[str, torch.Tensor]:
        key = (str(self.cfg.cache_dir), minibatch_index)
        acts: Optional[Dict[str, torch.Tensor]] = _RAM.get(key)
        if acts is None:
            loaded = orig(self, minibatch_index, minibatch_tokens, use_cache)
            fresh: Dict[str, torch.Tensor] = {}
            for name, value in loaded.items():
                value = value.to(device)
                as_bf16 = value.to(torch.bfloat16)
                if not torch.equal(as_bf16.to(value.dtype), value):
                    raise ValueError(
                        f"{name} in minibatch {minibatch_index} is not bf16-exact; "
                        "the RAM cache would lose precision"
                    )
                fresh[name] = as_bf16.cpu().contiguous().pin_memory()
            _RAM[key] = acts = fresh
        return {
            name: value.to(device, non_blocking=True).to(out_dtype)
            for name, value in acts.items()
        }

    FeatureDataGenerator.get_model_acts = get_model_acts  # type: ignore[method-assign]
