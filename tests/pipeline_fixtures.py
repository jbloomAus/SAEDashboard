"""A tiny fake Neuronpedia export, for the release pipeline tests."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from sae_dashboard.neuronpedia.pipeline.exports import write_jsonl_gz
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, spec_from_dict

MODEL_ID = "test-model"
SET_NAME = "res-test"
LAYER = 3
SOURCE_ID = f"{LAYER}-{SET_NAME}"
CREATOR_ID = "clkht01d40000jv08hvalcvly"


def make_spec(exports_dir: str, **autointerp: Any) -> ReleaseSpec:
    return spec_from_dict(
        {
            "release": {
                "id": "test-release",
                "title": "Test release",
                "creator_name": "Tester",
                "creator_id": CREATOR_ID,
            },
            "model": {
                "id": MODEL_ID,
                "display_name": "Test Model",
                "layers": 12,
                "neurons_per_layer": 64,
            },
            "sources": [
                {
                    "kind": "sae",
                    "set_name": SET_NAME,
                    "set_description": "Residual - test",
                    "layers": [LAYER],
                    "default": True,
                }
            ],
            "autointerp": {
                "embeddings": False,
                "concurrency": 4,
                "flush_every": 2,
                **autointerp,
            },
            "destinations": {"exports_dir": exports_dir},
        }
    )


def _feature(index: int, max_act: float, frac_nonzero: float = 0.01) -> Dict[str, Any]:
    return {
        "modelId": MODEL_ID,
        "layer": SOURCE_ID,
        "index": str(index),
        "creatorId": CREATOR_ID,
        "createdAt": "2026-01-01T00:00:00",
        "maxActApprox": max_act,
        "hasVector": False,
        "vector": [],
        "vectorLabel": None,
        "hookName": None,
        "neg_str": ["a", "b"],
        "neg_values": [-1.0, -0.5],
        "pos_str": ["Ġcat", "Ġdog"],
        "pos_values": [1.0, 0.5],
        "frac_nonzero": frac_nonzero,
        "freq_hist_data_bar_heights": [1.0],
        "freq_hist_data_bar_values": [0.5],
    }


def _activation(index: int, n: int, top: float, shared: bool = False) -> Dict[str, Any]:
    values = [0.0, top, top / 2]
    return {
        "id": f"act-{index}-{n}",
        "tokens": (
            ["<bos>", "Ġshared", f"Ġx{n}"]
            if shared
            else ["<bos>", f"Ġword{index}", f"Ġx{n}"]
        ),
        "index": str(index),
        "layer": SOURCE_ID,
        "modelId": MODEL_ID,
        "maxValue": max(values),
        "maxValueTokenIndex": values.index(max(values)),
        "minValue": min(values),
        "values": values,
        "creatorId": CREATOR_ID,
        "createdAt": "2026-01-01T00:00:00",
        "dfaValues": [],
        "lossValues": [],
        "binMin": None,
        "binMax": None,
        "binContains": None,
        "qualifyingTokenIndex": 1,
    }


def write_fake_export(
    exports_dir: str,
    n_features: int = 6,
    dead: Optional[List[int]] = None,
    sparse: Optional[List[int]] = None,
    rounded_to_zero: Optional[List[int]] = None,
    shared_text: bool = False,
) -> str:
    """Two feature batches. Features in ``dead`` never fire; features in
    ``sparse`` have frac_nonzero 1e-7, below the default threshold."""
    dead = dead or []
    sparse = sparse or []
    source_dir = os.path.join(exports_dir, MODEL_ID, SOURCE_ID)
    os.makedirs(source_dir, exist_ok=True)
    meta = {
        "release.jsonl": {
            "name": "test-release",
            "description": "Test release",
            "creatorName": "Tester",
            "creatorId": CREATOR_ID,
            "visibility": "PUBLIC",
            "urls": [],
            "createdAt": "2026-01-01T00:00:00",
        },
        "model.jsonl": {
            "id": MODEL_ID,
            "instruct": False,
            "creatorId": CREATOR_ID,
            "displayNameShort": MODEL_ID,
            "displayName": MODEL_ID,
            "tlensId": None,
            "dimension": None,
            "visibility": "PUBLIC",
            "inferenceEnabled": False,
            "layers": 0,
            "neuronsPerLayer": 0,
            "owner": "",
            "createdAt": "2026-01-01T00:00:00",
            "updatedAt": "2026-01-01T00:00:00",
        },
        "sourceset.jsonl": {
            "modelId": MODEL_ID,
            "name": SET_NAME,
            "creatorId": CREATOR_ID,
            "hasDashboards": True,
            "visibility": "PUBLIC",
            "description": "Residual - test",
            "type": "",
            "creatorName": "Tester",
            "urls": None,
            "releaseName": "test-release",
            "createdAt": "2026-01-01T00:00:00",
        },
        "source.jsonl": {
            "id": SOURCE_ID,
            "modelId": MODEL_ID,
            "setName": SET_NAME,
            "creatorId": CREATOR_ID,
            "hasDashboards": True,
            "inferenceEnabled": False,
            "inferenceHosts": [],
            "visibility": "PUBLIC",
            "dataset": "test/dataset",
            "num_prompts": 8,
            "num_tokens_in_prompt": 3,
            "createdAt": "2026-01-01T00:00:00",
        },
    }
    for name, row in meta.items():
        with open(os.path.join(source_dir, name), "w") as f:
            f.write(json.dumps(row) + "\n")
    half = (n_features + 1) // 2
    for batch, indexes in enumerate([range(0, half), range(half, n_features)]):
        features = []
        activations = []
        for i in indexes:
            top = 0.0 if i in dead else 1.0 + i
            frac = 1e-7 if i in sparse else 0.01
            if i in (rounded_to_zero or []):
                frac = 0.0
            features.append(_feature(i, top, frac))
            for n in range(3):
                activations.append(_activation(i, n, top, shared_text))
        write_jsonl_gz(
            os.path.join(source_dir, "features", f"batch-{batch}.jsonl.gz"), features
        )
        write_jsonl_gz(
            os.path.join(source_dir, "activations", f"batch-{batch}.jsonl.gz"),
            activations,
        )
    return source_dir
