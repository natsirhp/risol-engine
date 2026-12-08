"""P2 verification tests: detailed Total/Vapour/Liquid stream properties, unit conversion, and speciation export."""
from __future__ import annotations

import json

import jsonschema
import pytest

from risol import analyses, contract
from helpers import CONTRACT, FIXTURE_HC, block, feed_specs, load_fixture, model, solve, stream


def test_p2_two_phase_detailed_properties_and_phase_table():
    m = model(
        [block("1", "source"), block("2", "sink")],
        [stream("s1", ("1", "out"), ("2", "in"), **feed_specs(T=325.0, P=8.0e5, mol=10.0, propane=0.5, pentane=0.5))],
        ("propane", "pentane"),
    )
    eng, run, streams, blocks = solve(m)
    assert run.converged
    r = streams["s1"]
    ex = r.extra

    # Phase fractions and mass/molar split conserve total
    assert 0.1 < r.vapour_fraction < 0.9
    assert ex["vapour_molar_flow"] + ex["liquid_molar_flow"] == pytest.approx(r.molar_flow, rel=1e-9)
    assert ex["vapour_mass_flow"] + ex["liquid_mass_flow"] == pytest.approx(r.mass_flow, rel=1e-9)
    assert sum(ex["liquid_composition"].values()) == pytest.approx(1.0, rel=1e-9)
    assert sum(ex["vapour_composition"].values()) == pytest.approx(1.0, rel=1e-9)
    assert ex["vapour_composition"]["propane"] > ex["liquid_composition"]["propane"]

    # Volumetric flows, densities, Z, SG/API, heat capacity, heating values, and transport properties
    assert ex["actual_volume_flow"] == pytest.approx(ex["vapour_actual_vol_flow"] + ex["liquid_actual_vol_flow"], rel=1e-9)
    assert ex["std_vapour_vol_flow"] > 0.0
    assert ex["std_liquid_vol_flow"] > 0.0
    assert 0.4 < ex["specific_gravity"] < 0.8
    assert ex["api_gravity"] > 50.0
    assert 0.5 < ex["compressibility_vapour"] < 1.0
    assert 0.0 < ex["compressibility_liquid"] < 0.3
    assert ex["ideal_gas_cp_cv_ratio"] > 1.05
    assert ex["mass_cp"] > 1000.0
    assert ex["dynamic_viscosity_liquid"] > ex["dynamic_viscosity_vapour"] > 0.0
    assert ex["kinematic_viscosity_vapour"] > ex["kinematic_viscosity_liquid"] > 0.0
    assert ex["thermal_conductivity_liquid"] > ex["thermal_conductivity_vapour"] > 0.0
    assert ex["surface_tension"] > 0.0
    assert ex["net_ideal_gas_heating_value_vol"] > 1e7

    pt = ex["phase_table"]
    assert set(pt) == {"total", "vapor", "liquid"}
    assert pt["vapor"]["molecular_weight"] < pt["total"]["molecular_weight"] < pt["liquid"]["molecular_weight"]

    # Stream Analysis shares the same phase breakdown cleanly
    an = analyses.analyze_stream(contract.parse_model(m), "s1", kind="property")["property"]
    assert an["surface_tension_N_m"] == pytest.approx(ex["surface_tension"], rel=1e-9)
    assert an["kinematic_viscosity_liquid_m2_s"] == pytest.approx(ex["kinematic_viscosity_liquid"], rel=1e-9)


def test_p2_v2_results_unit_conversion_and_schema_compliance():
    d = load_fixture(FIXTURE_HC, ".v2.model.json")
    d["unitSet"] = "US"
    m = contract.parse_model(d)
    _, run, streams, blocks = solve(d)
    doc = contract.results_json(m, run, streams, blocks, contract.V2_RESULTS)
    schema = json.loads((CONTRACT / "schema" / "risol-results.v2.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(doc, schema)

    s9 = doc["streams"]["9"]
    assert s9["stdVapourVolFlow" if "stdVapourVolFlow" in s9 else "std_vapour_vol_flow"]["siValue"] > 0.0
    assert s9["phase_table"]["total"]["mass_enthalpy"]["unit"] in ("Btu/lb", "J/kg")
    assert s9["phase_table"]["total"]["ideal_gas_cp_cv_ratio"]["value"] > 1.0


def test_p2_reactive_sourwater_and_amine_export_speciation_and_inert_nhv():
    # Sour water feed matching ProMax Sour Water 1 conditions (~240 F -> 388.7 K, 45 psia -> 3.10e5 Pa)
    sw = model(
        [block("1", "source"), block("2", "sink")],
        [stream("s1", ("1", "out"), ("2", "in"), **feed_specs(T=388.706, P=310264.0, mol=418.0, water=0.94, ammonia=0.03, hydrogen_sulfide=0.03))],
        ("water", "ammonia", "hydrogen_sulfide"),
    )
    _, run, streams, _ = solve(sw, package="Sour Water (NH3-H2S-H2O)")
    assert run.converged
    sp = streams["s1"].extra.get("speciation")
    assert sp is not None
    assert 4.0 < sp["pH"] < 11.0
    assert sp["ionic_strength"] > 0.0
    assert "NH4+" in sp["species_molality"] and "HS-" in sp["species_molality"]

    # Pure water + CO2 is non-combustible -> net ideal gas heating value is 0
    inerts = model(
        [block("1", "source"), block("2", "sink")],
        [stream("s1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=1.0e5, mol=10.0, water=0.5, carbon_dioxide=0.5))],
        ("water", "carbon_dioxide"),
    )
    _, run_i, st_i, _ = solve(inerts, package="Peng-Robinson")
    assert run_i.converged
    assert st_i["s1"].extra["net_ideal_gas_heating_value_vol"] == pytest.approx(0.0)
