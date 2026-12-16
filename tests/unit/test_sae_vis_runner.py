import json
from pathlib import Path

import pytest
import torch
from jaxtyping import Int
from sae_lens import SAE
from syrupy.assertion import SnapshotAssertion
from torch import Tensor
from transformer_lens import HookedTransformer

from sae_dashboard.components_config import SequencesConfig
from sae_dashboard.data_writing_fns import (
    save_feature_centric_vis,
    save_prompt_centric_vis,
)
from sae_dashboard.sae_vis_data import SaeVisConfig, SaeVisData
from sae_dashboard.sae_vis_runner import SaeVisRunner

ROOT_DIR = Path(__file__).parent.parent.parent
N_FEATURES = 32
# TEST_DEVICE = get_device()
TEST_DEVICE = "cpu"
TEST_DTYPE = "float32"


@pytest.fixture()
def cache_path() -> Path:
    return Path("tests/fixtures/cache_unit")


@pytest.fixture(
    params=[
        {
            "hook_point": "blocks.2.hook_resid_pre",
            "features": list(range(N_FEATURES)),
            "minibatch_size_features": N_FEATURES,
            "minibatch_size_tokens": 2,
            "perform_ablation_experiments": False,
            "device": TEST_DEVICE,
            "dtype": TEST_DTYPE,
        },
        {
            "hook_point": "blocks.2.hook_resid_pre",
            "features": list(range(N_FEATURES)),
            "minibatch_size_features": N_FEATURES,
            "minibatch_size_tokens": 2,
            "perform_ablation_experiments": False,
            "device": TEST_DEVICE,
            "dtype": TEST_DTYPE,
            # this doesn't take an arg for the buffer so we use the name + an if statement
            # TODO: make this more elegant
        },
    ],
    ids=["default", "neuronpedia"],
)
def cfg(request: pytest.FixtureRequest, cache_path: Path) -> SaeVisConfig:
    cfg = SaeVisConfig(**request.param, cache_dir=cache_path)
    if "neuronpedia" in request.node.name:
        cfg.feature_centric_layout.seq_cfg = SequencesConfig(
            stack_mode="stack-all",
            buffer=None,  # type: ignore
            compute_buffer=True,
            n_quantiles=5,
            top_acts_group_size=20,
            quantile_group_size=5,
        )
    return cfg


@pytest.fixture()
def sae_vis_data(
    cfg: SaeVisConfig,
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tokens: Int[Tensor, "batch seq"],
) -> SaeVisData:
    autoencoder.cfg.device = TEST_DEVICE
    autoencoder.to(TEST_DEVICE)
    data = SaeVisRunner(cfg).run(encoder=autoencoder, model=model, tokens=tokens)  # type: ignore
    return data


def test_SaeVisData_create_results_look_reasonable(
    tokens: Int[Tensor, "batch seq"],
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    cfg: SaeVisConfig,
):
    sae_vis_data = SaeVisRunner(cfg).run(
        encoder=autoencoder, model=model, tokens=tokens  # type: ignore
    )
    assert sae_vis_data.encoder == autoencoder
    assert sae_vis_data.model == model
    assert sae_vis_data.cfg == cfg
    # kurtosis and skew are both empty, is this itentional?
    assert len(sae_vis_data.feature_stats.max) == N_FEATURES
    assert len(sae_vis_data.feature_stats.frac_nonzero) == N_FEATURES
    assert len(sae_vis_data.feature_stats.quantile_data) == N_FEATURES
    assert len(sae_vis_data.feature_stats.quantiles) > 1000
    for val in sae_vis_data.feature_stats.max:
        assert val >= 0
    for val in sae_vis_data.feature_stats.frac_nonzero:
        assert 0 <= val <= 1
    for prev_val, next_val in zip(
        sae_vis_data.feature_stats.quantiles[:-1],
        sae_vis_data.feature_stats.quantiles[1:],
    ):
        assert prev_val <= next_val
    for bounds, prec in sae_vis_data.feature_stats.ranges_and_precisions:
        assert len(bounds) == 2
        assert bounds[0] <= bounds[1]
        assert prec > 0
    # each feature should get its own key
    assert set(sae_vis_data.feature_data_dict.keys()) == set(range(N_FEATURES))


@pytest.mark.parametrize("show_first_token", [False, True])
def test_SaeVisRunner_show_first_token(
    tokens: Int[Tensor, "batch seq"],
    model: HookedTransformer,
    autoencoder: SAE,  # type: ignore
    tmp_path: Path,
    show_first_token: bool,
):
    cfg = SaeVisConfig(
        hook_point="blocks.2.hook_resid_pre",
        features=list(range(N_FEATURES)),
        minibatch_size_features=N_FEATURES,
        minibatch_size_tokens=2,
        device=TEST_DEVICE,
        dtype=TEST_DTYPE,
        cache_dir=tmp_path,
        show_first_token=show_first_token,
    )
    cfg.feature_centric_layout.seq_cfg = SequencesConfig(
        stack_mode="stack-all",
        buffer=None,  # type: ignore
        compute_buffer=True,
        n_quantiles=5,
        top_acts_group_size=20,
        quantile_group_size=5,
    )
    data = SaeVisRunner(cfg).run(encoder=autoencoder, model=model, tokens=tokens)  # type: ignore

    with torch.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=cfg.hook_point)
        expected = autoencoder.encode(cache[cfg.hook_point])[..., :N_FEATURES]
    first = 0 if show_first_token else 1
    n_checked = 0
    for feat, feature_data in data.feature_data_dict.items():
        for group in feature_data.sequence_data.seq_group_data:
            for seq in group.seq_data:
                row = seq.original_index
                assert seq.token_ids == tokens[row, first:].tolist()
                assert seq.feat_acts == pytest.approx(
                    expected[row, first:, feat].tolist(), abs=1e-3
                )
                n_checked += 1
    assert n_checked > 0


def test_SaeVisData_create_and_save_feature_centric_vis(
    sae_vis_data: SaeVisData,
    tmp_path: Path,
):
    # tmp_path = Path(".") # when you want to manually inspect it.
    save_path = tmp_path / "feature_centric_vis.html"
    save_feature_centric_vis(sae_vis_data=sae_vis_data, filename=save_path)
    assert (save_path).exists()
    with open(save_path) as f:
        html_contents = f.read()

    # all the CSS should be in the HTML
    css_files = (ROOT_DIR / "sae_dashboard" / "css").glob("*.css")
    assert len(list(css_files)) > 0
    for css_file in css_files:
        with open(css_file) as f:
            assert f.read() in html_contents

    # all the JS should be in the HTML
    js_files = (ROOT_DIR / "sae_dashboard" / "js").glob("*.js")
    assert len(list(js_files)) > 0
    for js_file in js_files:
        with open(js_file) as f:
            assert f.read() in html_contents

    # all the HTML templates should be in the HTML
    html_files = (ROOT_DIR / "sae_dashboard" / "html").glob("*.html")
    assert len(list(html_files)) > 0
    for html_file in html_files:
        with open(html_file) as f:
            assert f.read() in html_contents

    assert json.dumps(sae_vis_data.feature_stats.aggdata) in html_contents


def test_save_prompt_centric_vis(
    sae_vis_data: SaeVisData,
    tmp_path: Path,
):
    # tmp_path = Path(".") # when you want to manually inspect it.
    save_path = tmp_path / "prompt_centric_vis.html"
    prompt = "Hello world, this is a prompt"
    save_prompt_centric_vis(
        sae_vis_data,
        prompt=prompt,
        filename=save_path,
        metric="act_size",
        seq_pos=1,
    )
    assert save_path.exists()
    html_contents = save_path.read_text()

    # the CSS should be inlined in the HTML
    css_files = list((ROOT_DIR / "sae_dashboard" / "css").glob("*.css"))
    assert len(css_files) > 0
    for css_file in css_files:
        assert css_file.read_text() in html_contents

    # the dropdowns should list the prompt's tokens, starting on the requested metric & seq pos
    str_toks = sae_vis_data.model.tokenizer.tokenize(prompt)  # type: ignore
    for i, tok in enumerate(str_toks):
        assert json.dumps(f"{tok!r} ({i})")[1:-1] in html_contents
    assert json.dumps(f"act_size|{str_toks[1]!r} (1)")[1:-1] in html_contents

    # the prompt data should line up with the prompt's tokens (no BOS position)
    for feature_data in sae_vis_data.feature_data_dict.values():
        assert feature_data.prompt_data is not None
        assert len(feature_data.prompt_data.token_ids) == len(str_toks)
        assert len(feature_data.prompt_data.feat_acts) == len(str_toks)


def test_SaeVisData_save_json_snapshot(
    sae_vis_data: SaeVisData,
    tmp_path: Path,
    snapshot: SnapshotAssertion,
):
    save_path = tmp_path / "feature_data.json"

    sae_vis_data.save_json(save_path)

    # load in fixtures/feature_data.json and do a diff
    with open(save_path) as f:
        saved_json = json.load(f)

    assert saved_json.keys() == {"feature_data_dict", "feature_stats"}

    # are the feature statistics unchanged?
    assert saved_json["feature_stats"].keys() == {
        "max",
        "skew",
        "kurtosis",
        "frac_nonzero",
        "quantile_data",
        "quantiles",
        "ranges_and_precisions",
    }
    # round very heavily, since there's lots of floating point problems with this test. Just pray this works
    # assert round_floats_deep(saved_json["feature_stats"], ndigits=2) == snapshot

    # are the feature data dictionaries unchanged?
    assert saved_json["feature_data_dict"].keys() == {str(i) for i in range(N_FEATURES)}
