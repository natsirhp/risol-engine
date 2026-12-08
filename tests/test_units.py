"""Units layer (SimData SD-1): conversion, unit sets, the calorie option, display of results."""
import copy
import json

import jsonschema
import pytest

from risol import contract, units_si
from helpers import CONTRACT, FIXTURE_HC, load_fixture, solve


@pytest.fixture(autouse=True)
def default_calorie():
    units_si.set_calorie("IT")
    yield
    units_si.set_calorie("IT")


def test_round_trip_for_every_unit_of_every_set():
    for name in ("SI", "Metric", "US", "Field"):
        us = units_si.UnitSet(name)
        for q, u in us.units.items():
            if q in ("fraction", "dimensionless"):
                continue
            for si in (273.15, 1.0, 1.0e5, 12345.678):
                v = units_si.from_si(si, u, q)
                assert units_si.to_si(v, u, q) == pytest.approx(si, rel=1e-12, abs=1e-9), (name, q, u)


@pytest.mark.parametrize(
    "name,quantity,si,shown,unit",
    [
        ("SI", "temperature", 300.0, 300.0, "K"),
        ("Metric", "temperature", 373.15, 100.0, "°C"),
        ("US", "temperature", 373.15, 212.0, "°F"),
        ("Metric", "pressure", 601325.0, 6.01325, "bar(a)"),
        ("US", "pressure", 101325.0, 14.6959, "psia"),
        ("Metric", "energy_rate", 2500.0, 2.5, "kW"),
        ("Metric", "mass_flow", 1.0, 3600.0, "kg/h"),
        ("US", "energy_rate", 293.07111111, 1000.0, "Btu/h"),
    ],
)
def test_unit_set_display(name, quantity, si, shown, unit):
    v, u = units_si.UnitSet(name).show(si, quantity)
    assert u == unit and v == pytest.approx(shown, rel=1e-5)


def test_calorie_is_an_explicit_option_default_it():
    assert units_si.calorie() == "IT"
    assert units_si.to_si(1.0, "kcal", "energy") == pytest.approx(4186.8)
    assert units_si.to_si(1.0, "Gcal/h", "energy_rate") == pytest.approx(1.0e9 / 3600 * 4.1868)
    units_si.set_calorie("thermochemical")
    assert units_si.to_si(1.0, "kcal", "energy") == pytest.approx(4184.0)
    assert units_si.to_si(1.0, "cal/mol", "molar_enthalpy") == pytest.approx(4.184)
    # Btu, kJ and W do not depend on the calorie
    assert units_si.to_si(1.0, "Btu", "energy") == pytest.approx(1055.056)
    units_si.set_calorie("IT")
    assert units_si.to_si(1.0, "Btu", "energy") == pytest.approx(1055.056)
    assert units_si.to_si(1.0, "kJ", "energy") == 1000.0
    assert 1.0 * 4.1868 / 4.184 == pytest.approx(1.00066922, rel=1e-8)  # the 0.067 % that the option is about
    with pytest.raises(KeyError):
        units_si.set_calorie("french")


def test_a_model_selects_the_calorie_and_it_reaches_the_inputs():
    d = load_fixture(suffix=".v2.model.json")
    d["environment"].setdefault("options", {})["calorie"] = "thermochemical"
    d["blocks"][2]["params"]["duty"] = {"value": 100.0, "siValue": None, "unit": "kcal/h", "state": "user_specified"}
    # the heater (block 4 in the fixture) has an outlet-temperature spec; only the parse of the unit matters here
    m = contract.parse_model(copy.deepcopy(d))
    assert m.calorie == "thermochemical" and units_si.calorie() == "thermochemical"
    d["environment"]["options"]["calorie"] = "IT"
    contract.parse_model(copy.deepcopy(d))
    assert units_si.calorie() == "IT"
    d["environment"]["options"]["calorie"] = "bogus"
    with pytest.raises(contract.ContractError):
        contract.parse_model(copy.deepcopy(d))


def test_custom_unit_set_overrides_si():
    us = units_si.UnitSet("Custom", {"pressure": "bar(g)", "temperature": "°C"})
    assert us.show(601325.0, "pressure") == (pytest.approx(5.0), "bar(g)")
    assert us.show(300.0, "molar_flow")[1] == "mol/s"  # everything else stays SI
    with pytest.raises(KeyError):
        units_si.UnitSet("Custom", {"pressure": "furlongs"})
    with pytest.raises(KeyError):
        units_si.UnitSet("Imperial")


@pytest.mark.parametrize("name", ["SI", "Metric", "US", "Custom"])
def test_results_v2_show_the_unit_set_and_keep_the_si_value(name):
    d = load_fixture(FIXTURE_HC, ".v2.model.json")
    d["unitSet"] = name
    if name == "Custom":
        d["customUnits"] = {"pressure": "psig", "energy_rate": "Btu/h"}
    m = contract.parse_model(copy.deepcopy(d))
    eng, run, streams, blocks = solve(d)
    doc = contract.results_json(m, run, streams, blocks)
    jsonschema.validate(doc, json.loads((CONTRACT / "schema" / "risol-results.v2.schema.json").read_text(encoding="utf-8")))
    assert doc["unitSet"] == name
    sid = "9"
    p = doc["streams"][sid]["pressure"]
    assert p["siValue"] == pytest.approx(streams[sid].P)
    assert units_si.to_si(p["value"], p["unit"], "pressure") == pytest.approx(streams[sid].P, rel=1e-9)
    t = doc["streams"][sid]["temperature"]
    assert units_si.to_si(t["value"], t["unit"], "temperature") == pytest.approx(streams[sid].T, rel=1e-9)
    q = doc["blocks"]["4"]["duty"]
    assert units_si.to_si(q["value"], q["unit"], "energy_rate") == pytest.approx(blocks["4"].duty, rel=1e-9)
    expected_unit = {"SI": ("Pa", "K", "W"), "Metric": ("bar(a)", "°C", "kW"), "US": ("psia", "°F", "Btu/h"), "Custom": ("psig", "K", "Btu/h")}[name]
    assert (p["unit"], t["unit"], q["unit"]) == expected_unit
    # fractions and composition stay dimensionless
    assert doc["streams"][sid]["vapourFraction"]["unit"] == "-"
    assert all(v["unit"] == "-" for v in doc["streams"][sid]["composition"].values())


def test_v1_results_stay_in_si_whatever_the_model_says():
    d = load_fixture(FIXTURE_HC)
    eng, run, streams, blocks = solve(d)
    doc = contract.results_json(contract.parse_model(copy.deepcopy(d)), run, streams, blocks)
    assert doc["streams"]["9"]["P"] == pytest.approx(streams["9"].P) and doc["blocks"]["4"]["duty"] == pytest.approx(blocks["4"].duty)
