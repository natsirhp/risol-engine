"""Tests for R19: stream property/composition analysis, phase envelope, flash curve, transport vs T, hydrate declared."""
from __future__ import annotations

import pytest

from risol import analyses, contract
from tests.helpers import FIXTURE_HC, load_fixture


def test_stream_analysis_all_kinds_and_hydrate_declared():
    m = contract.parse_model(load_fixture(FIXTURE_HC))
    res = analyses.analyze_stream(m, "1", kind="all", points=8)
    assert res["format"] == "risol-stream-analysis"
    prop = res["property"]
    assert prop["temperature_K"] > 200.0
    assert prop["molecular_weight_kg_kmol"] > 10.0
    assert len(prop["components"]) == len(m.components)
    assert sum(c["mole_fraction"] for c in prop["components"]) == pytest.approx(1.0, rel=1e-6)

    env = res["phase_envelope"]
    assert len(env["bubble"]) >= 3
    assert len(env["dew"]) >= 3
    assert env["hydrate_curve"]["status"] == "unavailable"
    assert "cricondenbar" in env["markers"] and "cricondentherm" in env["markers"]

    fc = res["flash_curve"]
    assert len(fc["points"]) >= 5
    vfs = [p["VF"] for p in fc["points"]]
    assert vfs[-1] >= vfs[0]

    tr = res["transport_vs_t"]
    assert len(tr["points"]) >= 5
    assert any(p["viscosity_liquid"] is not None or p["viscosity_vapour"] is not None for p in tr["points"])


def test_stream_analysis_transport_props_use_phase_compositions(monkeypatch):
    # Two-phase propane/pentane mixture: _phase_transport_props must pass fl.x for liquid and fl.y for vapour, not bulk st.z
    m_tp = contract.parse_model({
        "format": "flowdraft-model",
        "version": 1,
        "units": "SI",
        "components": [{"id": "propane", "name": "Propane"}, {"id": "pentane", "name": "Pentane"}],
        "blocks": [{"id": "1", "tag": "FEED", "kind": "source", "params": {}}, {"id": "2", "tag": "PROD", "kind": "sink", "params": {}}],
        "streams": [{
            "id": "s1",
            "name": "s1",
            "role": "material",
            "from": {"block": "1", "port": "out"},
            "to": {"block": "2", "port": "in"},
            "specs": {"T": 325.0, "P": 8.0e5, "flow_molar": 10.0, "composition": {"propane": 0.5, "pentane": 0.5}, "basis": "mole"},
        }],
    })
    eng, _, st = analyses._resolve_stream_state(m_tp, "s1")
    assert st.fl is not None and st.fl.phases == "two-phase"
    calls = []
    orig = analyses._transport_props

    def spy(comp_ids, comp, T, P):
        calls.append(list(comp))
        return orig(comp_ids, comp, T, P)

    monkeypatch.setattr(analyses, "_transport_props", spy)
    prop = analyses._property_analysis(eng, st)
    assert len(calls) == 2
    assert calls[0] == pytest.approx(list(st.fl.x), abs=1e-12)
    assert calls[1] == pytest.approx(list(st.fl.y), abs=1e-12)
    assert calls[0] != pytest.approx(list(st.z), abs=1e-3)
    assert calls[1] != pytest.approx(list(st.z), abs=1e-3)
    assert prop["viscosity_liquid_Pa_s"] is not None and prop["viscosity_vapour_Pa_s"] is not None
    monkeypatch.undo()

    # Single-phase liquid (stream "2" pump discharge) has no vapour transport props; single-phase vapour ("4") has no liquid props.
    m = contract.parse_model(load_fixture(FIXTURE_HC))
    prop_liq = analyses.analyze_stream(m, "2", kind="property")["property"]
    assert prop_liq["vapour_fraction"] == pytest.approx(0.0)
    assert prop_liq["viscosity_vapour_Pa_s"] is None
    assert prop_liq["thermal_conductivity_vapour_W_m_K"] is None

    prop_vap = analyses.analyze_stream(m, "4", kind="property")["property"]
    assert prop_vap["vapour_fraction"] == pytest.approx(1.0)
    assert prop_vap["viscosity_liquid_Pa_s"] is None
    assert prop_vap["thermal_conductivity_liquid_W_m_K"] is None
