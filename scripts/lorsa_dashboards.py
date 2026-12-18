"""
Dashboards for Lorsa (low-rank sparse attention) checkpoints from Language-Model-SAEs,
through the normal NeuronpediaRunner pipeline.

    python scripts/lorsa_dashboards.py --lorsa-path /path/to/lorsa/layer_12 \\
        --model-name gemma-2-2b [usual neuronpedia_runner flags]

The checkpoint folder holds ``config.json`` and ``sae_weights.safetensors`` as written by
lm-saes; see ``sae_dashboard/lm_saes_lorsa.py``. ``--sae-set`` and ``--sae-path`` are
filled in if missing (they are unused).
"""

import argparse
import sys

from sae_dashboard.lm_saes_lorsa import LmSaesLorsa
from sae_dashboard.neuronpedia import neuronpedia_runner as npr

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--lorsa-path", required=True)
pre.add_argument("--model-name", required=True, help="TransformerLens model name")
pre.add_argument("--no-prepend-bos-meta", action="store_true")
known, rest = pre.parse_known_args()


class LorsaRunner(npr.NeuronpediaRunner):
    def _load_sae_or_transcoder(self):
        self.sae = LmSaesLorsa(
            known.lorsa_path,
            metadata=dict(
                model_name=known.model_name,
                prepend_bos=not known.no_prepend_bos_meta,
                dataset_path=self.cfg.huggingface_dataset_path,
                context_size=self.cfg.n_tokens_in_prompt,
            ),
            device=self.cfg.sae_device or "cuda",
        )
        if self.cfg.sae_dtype:
            self._apply_sae_dtype_override()


npr.NeuronpediaRunner = LorsaRunner  # main() instantiates this name

if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + rest
    if "--sae-path" not in rest:
        sys.argv += ["--sae-path", "unused"]
    if "--sae-set" not in rest:
        sys.argv += ["--sae-set", "unused"]
    npr.main()
