import pytest

from sae_dashboard.neuronpedia.pipeline.spec import SpecError, load_spec, spec_from_dict

BASE = {
    "release": {"id": "r", "title": "R"},
    "model": {"id": "m", "layers": 10},
    "sources": [{"kind": "sae", "set_name": "res-16k", "layers": [1, 2]}],
}


def test_sae_sources_expand_to_one_per_layer() -> None:
    spec = spec_from_dict(BASE)
    refs = spec.source_refs()
    assert [r.source_id for r in refs] == ["1-res-16k", "2-res-16k"]
    assert refs[0].rel_path("m") == "m/1-res-16k"
    assert spec.source_refs(["2"])[0].source_id == "2-res-16k"
    assert spec.source_refs(["1-res-16k"])[0].layer == 1


def test_neuron_sources_live_under_neurons() -> None:
    spec = spec_from_dict({**BASE, "sources": [{"kind": "neurons", "layers": [5]}]})
    (ref,) = spec.source_refs()
    assert ref.set_name == "neurons"
    assert ref.rel_path("m") == "m/neurons/5"


def test_unknown_keys_are_errors() -> None:
    with pytest.raises(SpecError, match="unknown key"):
        spec_from_dict({**BASE, "model": {"id": "m", "layer": 3}})
    with pytest.raises(SpecError, match="unknown top-level"):
        spec_from_dict({**BASE, "extra": {}})


def test_bad_values_are_errors() -> None:
    with pytest.raises(SpecError, match="kind"):
        spec_from_dict(
            {**BASE, "sources": [{"kind": "x", "set_name": "a", "layers": [1]}]}
        )
    with pytest.raises(SpecError, match="layers or source_ids"):
        spec_from_dict({**BASE, "sources": [{"kind": "sae", "set_name": "a"}]})
    with pytest.raises(SpecError, match="twice"):
        spec_from_dict(
            {
                **BASE,
                "sources": [
                    {"kind": "sae", "set_name": "a", "layers": [1]},
                    {"kind": "sae", "set_name": "a", "layers": [1]},
                ],
            }
        )
    with pytest.raises(SpecError, match="no source"):
        spec_from_dict(BASE).source_refs(["99"])


def test_default_source() -> None:
    spec = spec_from_dict(
        {**BASE, "sources": [{**BASE["sources"][0], "default": True}]}  # type: ignore[dict-item]
    )
    default = spec.default_source()
    assert default is not None and default.source_id == "1-res-16k"


def test_load_spec_from_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "spec.yaml"
    path.write_text(
        "release: {id: r, title: R}\n"
        "model: {id: m}\n"
        "sources:\n  - {kind: sae, set_name: s, source_ids: [7-s__l0_10]}\n"
        "destinations: {exports_dir: /tmp/x}\n"
    )
    spec = load_spec(str(path))
    (ref,) = spec.source_refs()
    assert ref.source_id == "7-s__l0_10" and ref.layer == 7
    assert spec.source_dir(ref) == "/tmp/x/m/7-s__l0_10"
