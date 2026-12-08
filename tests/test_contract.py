"""The model/results contract: both dialects parse, fixtures and results validate against the schemas, bad input is refused."""
import copy
import json
from pathlib import Path

import jsonschema
import pytest

from risol import contract
from risol.convert import v1_to_v2

from helpers import CONTRACT, FIXTURE, FIXTURE_COL, FIXTURE_HC, load_fixture

SCHEMAS = CONTRACT / "schema"
NAMES = [FIXTURE, FIXTURE_HC, FIXTURE_COL]


def schema(name: str) -> dict:
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("base", NAMES, ids=lambda p: Path(p).name)
@pytest.mark.parametrize(
    "suffix,schema_name",
    [
        (".model.json", "flowdraft-model.v1.schema.json"),
        (".results.json", "flowdraft-results.v1.schema.json"),
        (".v2.model.json", "risol-model.v2.schema.json"),
        (".v2.results.json", "risol-results.v2.schema.json"),
    ],
)
def test_fixture_validates_against_its_schema(base, suffix, schema_name):
    jsonschema.validate(load_fixture(base, suffix), schema(schema_name))


def test_schemas_are_valid_draft7():
    for p in SCHEMAS.glob("*.schema.json"):
        jsonschema.Draft7Validator.check_schema(json.loads(p.read_text(encoding="utf-8")))


def test_schema_rejects_a_broken_model():
    bad = load_fixture()
    del bad["blocks"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema("flowdraft-model.v1.schema.json"))
    bad = load_fixture(suffix=".v2.model.json")
    bad["version"] = 99
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema("risol-model.v2.schema.json"))


def test_v1_model_parses_with_si_values_and_catalogue_keys():
    m = contract.parse_model(load_fixture())
    assert m.dialect == "flowdraft-v1"
    assert [b.unit_op for b in sorted(m.blocks, key=lambda b: int(b.id))] == ["source", "pump", "heater", "flash_tank", "sink", "sink"]
    feed = next(s for s in m.streams if s.src and m.block(s.src.block).unit_op == "source")
    assert feed.spec.temperature == pytest.approx(298.15)
    assert feed.spec.pressure == pytest.approx(101325.0)
    assert feed.spec.mass_flow == pytest.approx(1000 / 3600)
    assert feed.spec.composition == {"water": 0.7, "ethanol": 0.3}
    pump = next(b for b in m.blocks if b.unit_op == "pump")
    assert pump.spec("outlet_pressure") == pytest.approx(601325.0)  # 5 bar(g)


def test_v2_model_is_equivalent_to_v1():
    a = contract.parse_model(load_fixture())
    b = contract.parse_model(load_fixture(suffix=".v2.model.json"))
    assert b.dialect == "risol-v2"
    assert [(x.id, x.unit_op) for x in a.blocks] == [(x.id, x.unit_op) for x in b.blocks]
    for x, y in zip(a.blocks, b.blocks):
        assert {k: p.value for k, p in x.params.items() if p.specified} == pytest.approx({k: p.value for k, p in y.params.items() if p.specified})
    assert [(s.id, s.spec) for s in a.streams] == [(s.id, s.spec) for s in b.streams]
    assert b.package == "Peng-Robinson"


def test_conversion_is_deterministic_and_marks_the_dialect():
    v1 = load_fixture()
    c1, c2 = v1_to_v2(copy.deepcopy(v1)), v1_to_v2(copy.deepcopy(v1))
    assert c1 == c2
    assert c1["format"] == "risol-model" and c1["version"] == 2
    assert "environment" in c1 and "solverOptions" in c1


@pytest.mark.parametrize(
    "mutate,text",
    [
        (lambda d: d.update(format="something-else"), "format"),
        (lambda d: d.update(version=99), "version"),
        (lambda d: d.pop("blocks"), "blocks"),
        (lambda d: d["blocks"].append(copy.deepcopy(d["blocks"][0])), "duplicate"),
        (lambda d: d["streams"][0]["from"].update(block="nope"), "unknown block"),
    ],
)
def test_bad_models_are_refused_with_a_reason(mutate, text):
    d = load_fixture()
    mutate(d)
    with pytest.raises(contract.ContractError) as e:
        contract.parse_model(d)
    assert text in str(e.value).lower()


def test_load_model_rejects_text_that_is_not_json(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("not json", encoding="utf-8")
    with pytest.raises(contract.ContractError):
        contract.load_model(str(p))


def test_results_carry_every_stream_and_block_of_the_model():
    from helpers import solve

    data = load_fixture()
    eng, run, streams, blocks = solve(data)
    mdl = contract.parse_model(copy.deepcopy(data))
    for fmt, name in ((contract.V1_RESULTS, "flowdraft-results.v1.schema.json"), (contract.V2_RESULTS, "risol-results.v2.schema.json")):
        doc = contract.results_json(mdl, run, streams, blocks, fmt)
        jsonschema.validate(doc, schema(name))
        assert set(doc["streams"]) == {s.id for s in mdl.streams}
        assert set(doc["blocks"]) == {b.id for b in mdl.blocks}


def test_expected_results_match_a_fresh_solve():
    """The committed expected results are regression references: a re-solve reproduces them."""
    from helpers import solve

    expected = load_fixture(suffix=".results.json")
    _, _, streams, blocks = solve(load_fixture())
    for sid, st in expected["streams"].items():
        got = streams[sid]
        assert got.T == pytest.approx(st["T"], rel=1e-6)
        assert got.P == pytest.approx(st["P"], rel=1e-9)
        assert got.molar_flow == pytest.approx(st["flow_molar"], rel=1e-6, abs=1e-12)
    for bid, b in expected["blocks"].items():
        if b.get("duty") is not None:
            assert blocks[bid].duty == pytest.approx(b["duty"], rel=1e-5, abs=1e-6)
