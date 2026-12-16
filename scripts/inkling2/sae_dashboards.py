"""SAE dashboards for Inkling 2 Mini: the stock NeuronpediaRunner, plus the RAM
activation cache so feature batches after the first skip the disk.

    python sae_dashboards.py --sae-set inkling2-mini-mbt32k --sae-path SAE_DIR \
        --from-local-sae --huggingface --no-prepend-bos ...

All flags are passed through to sae_dashboard.neuronpedia.neuronpedia_runner.
Correlation sums run on the GPU (--corrcoef-device cuda) unless a device is given.
"""

import sys

import ram_cache

from sae_dashboard.neuronpedia import neuronpedia_runner as npr

if __name__ == "__main__":
    if "--no-ram-cache" in sys.argv:
        sys.argv.remove("--no-ram-cache")
    else:
        ram_cache.install()
    if "--corrcoef-device" not in sys.argv:
        sys.argv += ["--corrcoef-device", "cuda"]
    npr.main()
