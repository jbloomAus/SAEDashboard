"""
Neuron dashboards for Inkling 2 Mini MoE expert neurons, via the normal
NeuronpediaRunner pipeline with MoENeuronSAE as the "SAE".

Neuron index = expert * 1152 + unit, for the MoE at one effective layer (visit).

    python neuron_dashboards.py --visit 24 --n-prompts 24576 --output-dir /workspace/neurons_v24 \
        [--tokens-path /workspace/dash_sae/tokens_24576.pt] [--reuse-cache-dir DIR]

All other flags are passed through to sae_dashboard.neuronpedia.neuronpedia_runner.
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import ram_cache
import torch
import torch.nn as nn
from common import MODEL_ID, load_inkling

from sae_dashboard.looped_model_utils import get_loop_config
from sae_dashboard.moe_neurons import MoENeuronSAE
from sae_dashboard.neuronpedia import neuronpedia_runner as npr
from sae_dashboard.neuronpedia.neuronpedia_runner_config import NeuronpediaRunnerConfig

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--visit", type=int, default=24)
pre.add_argument("--reuse-cache-dir", default=None)
pre.add_argument(
    "--drop-model",
    action="store_true",
    help="With --reuse-cache-dir: free every decoder layer except the MoE's, since "
    "the hook activations come from the cache and the model never runs.",
)
pre.add_argument(
    "--no-ram-cache",
    action="store_true",
    help="Re-read the activation cache from disk for every feature batch.",
)
known, rest = pre.parse_known_args()
if not known.no_ram_cache:
    # MoENeuronSAE.encode casts to the model's bf16 anyway.
    ram_cache.install(out_dtype=torch.bfloat16)


class InklingNeuronRunner(npr.NeuronpediaRunner):
    def _load_sae_or_transcoder(self):
        model, tok = load_inkling(device=self.cfg.model_device or "cuda")
        self._inkling = (model, tok)
        self._physical = None
        loop = get_loop_config(model)
        assert loop is not None
        physical, pass_index = loop.effective_to_physical(known.visit)
        self._physical = physical
        moe = model.model.language_model.layers[physical].mlp
        print(f"visit {known.visit} = physical layer {physical}, pass {pass_index}")
        self.sae = MoENeuronSAE(
            moe,
            metadata=dict(
                model_name=MODEL_ID,
                hook_name=f"blocks.{known.visit}.mlp.hook_in",
                prepend_bos=False,
                dataset_path=self.cfg.huggingface_dataset_path,
                context_size=self.cfg.n_tokens_in_prompt,
                neuron_kind="moe_expert_unit",
                neuron_index="expert * d_ff + unit",
                d_ff=1152,
            ),
            device=self.cfg.sae_device or "cuda",
        )

    def _initialize_model(self):
        self.hook_name = self.sae.cfg.metadata.hook_name  # type: ignore
        self.model, self.tokenizer = self._inkling  # type: ignore
        self._add_to_tokens_method()
        if known.drop_model:
            self._drop_model()
        elif self.cfg.free_unused_model_layers:
            self._free_unused_model_layers()

    def _drop_model(self):
        if not known.reuse_cache_dir:
            raise ValueError("--drop-model needs --reuse-cache-dir")
        n_mb = math.ceil(self.cfg.n_prompts_total / self.cfg.n_prompts_in_forward_pass)
        cache = Path(known.reuse_cache_dir)
        missing = [
            i for i in range(n_mb) if not (cache / f"model_activations_{i}.pt").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} cached minibatches missing in {cache} (first: {missing[:5]}); "
                "can't drop the model"
            )
        lm: Any = self.model.model.language_model  # type: ignore
        for i in range(len(lm.layers)):
            if i != self._physical:
                for p in lm.layers[i].parameters():
                    p.data = torch.empty(0, device=p.device, dtype=p.dtype)
                lm.layers[i] = nn.Identity()
        if getattr(self.model.model, "vision_tower", None) is not None:  # type: ignore
            for p in self.model.model.vision_tower.parameters():  # type: ignore
                p.data = torch.empty(0, device=p.device, dtype=p.dtype)
        torch.cuda.empty_cache()
        print(
            "Dropped all decoder layers except",
            self._physical,
            "GPU GB now",
            torch.cuda.memory_allocated() / 1e9,
        )


_orig_init = InklingNeuronRunner.__init__


def _init(self: InklingNeuronRunner, cfg: NeuronpediaRunnerConfig) -> None:
    _orig_init(self, cfg)
    if known.reuse_cache_dir:
        self.cached_activations_dir = Path(known.reuse_cache_dir)
        print("Reusing cached hook activations from", self.cached_activations_dir)


InklingNeuronRunner.__init__ = _init  # type: ignore
npr.NeuronpediaRunner = InklingNeuronRunner  # main() instantiates this name

if __name__ == "__main__":
    sys.argv = (
        [sys.argv[0]]
        + rest
        + [
            "--sae-path",
            "unused",
            "--huggingface",
            "--no-prepend-bos",
        ]
        + ([] if "--corrcoef-device" in rest else ["--corrcoef-device", "cuda"])
    )
    npr.main()
