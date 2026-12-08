"""Unit operations: balances, spec handling, degree-of-freedom messages."""
import numpy as np
import pytest

from helpers import block, codes, feed_specs, model, solve, stream

HC = ("propane", "butane", "pentane")
Z = dict(propane=0.4, butane=0.35, pentane=0.25)


def chain(op: dict, n_out: int = 1, comps=HC, z=Z, T=300.0, P=1.0e6, mol=10.0, extra_blocks=(), extra_streams=()):
    """source (1) -> op (2) -> sinks (3..): a one-block flowsheet."""
    blocks = [block("1", "source"), op] + [block(str(10 + i), "sink") for i in range(n_out)] + list(extra_blocks)
    streams = [stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=T, P=P, mol=mol, **z))]
    streams += [stream(str(2 + i), ("2", f"out{i}"), (str(10 + i), "in")) for i in range(n_out)]
    streams += list(extra_streams)
    return model(blocks, streams, comps)


def H(streams, sid):
    return streams[sid].extra["enthalpy_flow"]


def test_heater_duty_equals_enthalpy_change_and_outlet_t_is_met():
    eng, run, st, bl = solve(chain(block("2", "heater", {"outlet_temperature": 350.0})))
    assert st["2"].T == pytest.approx(350.0)
    assert bl["2"].duty == pytest.approx(H(st, "2") - H(st, "1"), rel=1e-9)
    assert bl["2"].duty > 0 and bl["2"].status in ("solved", "approximate")


def test_heater_with_duty_spec_hits_the_duty_and_round_trips_temperature():
    _, _, st0, bl0 = solve(chain(block("2", "heater", {"outlet_temperature": 340.0})))
    _, _, st, bl = solve(chain(block("2", "heater", {"duty": bl0["2"].duty})))
    assert st["2"].T == pytest.approx(340.0, abs=1e-5)


def test_heater_with_vapour_fraction_spec():
    _, _, st, _ = solve(chain(block("2", "heater", {"vapour_fraction": 0.5}), P=5e5, T=280.0))
    assert st["2"].vapour_fraction == pytest.approx(0.5, abs=1e-6)


def test_cooler_duty_is_negative_for_heat_removed():
    _, _, st, bl = solve(chain(block("2", "cooler", {"outlet_temperature": 260.0}), T=320.0))
    assert bl["2"].duty < 0
    assert bl["2"].duty == pytest.approx(H(st, "2") - H(st, "1"), rel=1e-9)
    # a cooler given a positive "duty" means heat removed
    _, _, st2, bl2 = solve(chain(block("2", "cooler", {"duty": 5000.0}), T=320.0))
    assert bl2["2"].duty == pytest.approx(-5000.0, rel=1e-9)
    assert st2["2"].T < 320.0


def test_pump_work_follows_the_incompressible_formula():
    _, _, st, bl = solve(chain(block("2", "pump", {"outlet_pressure": 3e6, "efficiency": 0.7}), T=280.0, P=1e6, mol=5.0))
    s_in = st["1"]
    rho = s_in.extra["density_liquid"]
    m_dot = s_in.mass_flow
    shaft = m_dot / rho * (3e6 - 1e6) / 0.7
    assert bl["2"].power == pytest.approx(shaft, rel=1e-3)  # rho taken at the inlet; the formula is the same one
    assert H(st, "2") - H(st, "1") == pytest.approx(bl["2"].power, rel=1e-9)  # H_out = H_in + W
    assert st["2"].T > st["1"].T  # the inefficiency heats the liquid


def test_pump_default_efficiency_is_reported_and_bad_values_refused():
    _, run, _, bl = solve(chain(block("2", "pump", {"outlet_pressure": 3e6}), T=280.0))
    assert any("0.75" in m for m in bl["2"].messages)
    _, run, _, bl = solve(chain(block("2", "pump", {"outlet_pressure": 3e6, "efficiency": 1.4}), T=280.0))
    assert bl["2"].status == "failed" and "W-OVERSPEC" in codes(run)
    _, run, _, bl = solve(chain(block("2", "pump", {"outlet_pressure": 5e5}), T=280.0))  # below the inlet pressure
    assert bl["2"].status == "failed"


def test_valve_is_isenthalpic_and_flashes_across_a_pressure_drop():
    _, _, st, bl = solve(chain(block("2", "valve", {"outlet_pressure": 3e5}), T=300.0, P=2e6))
    assert H(st, "2") == pytest.approx(H(st, "1"), rel=1e-9)
    assert st["2"].P == pytest.approx(3e5)
    assert st["2"].vapour_fraction > 0  # liquid at 20 bar, 300 K: it flashes and cools
    assert st["2"].T < st["1"].T


def test_valve_without_a_pressure_spec_is_refused_and_downstream_is_skipped():
    """Cv sizing is not in E1: the catalogue's degree-of-freedom check asks for an outlet pressure or a drop."""
    _, run, st, bl = solve(chain(block("2", "valve", {"cv": 50.0})))
    assert bl["2"].status == "failed" and "W-MISSPEC" in codes(run)
    assert bl["10"].status == "skipped" and "E-SKIPPED" in codes(run)
    assert st["2"].status in ("failed", "empty")


def test_flash_balances_and_fugacities():
    op = block("2", "flash", {"pressure": 4e5, "duty": 0.0}, ports=[("in", "inlet")])
    eng, run, st, bl = solve(chain(op, n_out=2, T=320.0, P=2e6))
    # outlets of a flash: vapour first, liquid second (stream ids 2 and 3)
    feed, vap, liq = st["1"], st["2"], st["3"]
    assert vap.vapour_fraction == pytest.approx(1.0) and liq.vapour_fraction == pytest.approx(0.0)
    assert vap.molar_flow + liq.molar_flow == pytest.approx(feed.molar_flow, rel=1e-9)
    for c in HC:
        assert vap.molar_flow * vap.composition[c] + liq.molar_flow * liq.composition[c] == pytest.approx(feed.molar_flow * feed.composition[c], rel=1e-9)
    assert H(st, "2") + H(st, "3") == pytest.approx(H(st, "1"), rel=1e-8)  # adiabatic
    assert vap.T == pytest.approx(liq.T)
    assert vap.composition["propane"] > liq.composition["propane"]
    # equality of fugacities at the outlet conditions
    pp = eng.ctx.pp
    x = np.array([liq.composition[c] for c in HC])
    y = np.array([vap.composition[c] for c in HC])
    lnl = pp._lnphi("l", vap.T, 4e5, x) + np.log(x)
    lng = pp._lnphi("g", vap.T, 4e5, y) + np.log(y)
    assert np.max(np.abs(lnl - lng)) < 1e-5


def test_flash_with_temperature_spec_reports_the_duty():
    op = block("2", "flash", {"pressure": 4e5, "temperature": 300.0})
    _, _, st, bl = solve(chain(op, n_out=2, T=320.0, P=2e6))
    assert st["2"].T == pytest.approx(300.0)
    assert bl["2"].duty == pytest.approx(H(st, "2") + H(st, "3") - H(st, "1"), rel=1e-8)


def test_flash_single_phase_gives_a_zero_flow_outlet_and_a_warning():
    op = block("2", "flash", {"pressure": 2e6, "temperature": 250.0})
    _, run, st, bl = solve(chain(op, n_out=2, T=320.0, P=2e6))
    assert st["2"].molar_flow == pytest.approx(0.0, abs=1e-12)
    assert "W-ZEROFLOW" in codes(run)


def two_feed_mixer(T1=300.0, T2=350.0, dp=None):
    params = {"pressure_drop": dp} if dp is not None else {}
    blocks = [block("1", "source"), block("2", "source"), block("3", "mixer", params), block("4", "sink")]
    streams = [
        stream("1", ("1", "out"), ("3", "in1"), **feed_specs(T=T1, P=1e6, mol=4.0, propane=1.0, butane=0.0, pentane=0.0)),
        stream("2", ("2", "out"), ("3", "in2"), **feed_specs(T=T2, P=9e5, mol=6.0, propane=0.0, butane=0.5, pentane=0.5)),
        stream("3", ("3", "out"), ("4", "in")),
    ]
    return model(blocks, streams, HC)


def test_mixer_conserves_moles_and_energy_and_takes_the_lowest_pressure():
    _, _, st, bl = solve(two_feed_mixer())
    assert st["3"].molar_flow == pytest.approx(10.0)
    assert st["3"].composition["propane"] == pytest.approx(0.4)
    assert st["3"].P == pytest.approx(9e5)
    assert H(st, "3") == pytest.approx(H(st, "1") + H(st, "2"), rel=1e-8)
    assert 300.0 < st["3"].T < 350.0


def test_mixer_pressure_drop():
    _, _, st, _ = solve(two_feed_mixer(dp=1e5))
    assert st["3"].P == pytest.approx(8e5)


def splitter_model(**params):
    blocks = [block("1", "source"), block("2", "splitter", params), block("3", "sink"), block("4", "sink"), block("5", "sink")]
    streams = [
        stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=1e6, mol=12.0, **Z)),
        stream("2", ("2", "out1"), ("3", "in")),
        stream("3", ("2", "out2"), ("4", "in")),
    ]
    if len(params) == 2 or params.get("three"):
        streams.append(stream("4", ("2", "out3"), ("5", "in")))
    return model(blocks, streams, HC)


def test_splitter_two_outlets_one_fraction():
    _, _, st, _ = solve(splitter_model(split_fraction=0.25))
    assert st["2"].molar_flow == pytest.approx(3.0) and st["3"].molar_flow == pytest.approx(9.0)
    for sid in "23":
        assert st[sid].T == pytest.approx(300.0) and st[sid].composition["propane"] == pytest.approx(0.4)


def test_splitter_three_outlets_two_fractions():
    _, _, st, _ = solve(splitter_model(split_fraction_1=0.5, split_fraction_2=0.25))
    assert [st[s].molar_flow for s in "234"] == pytest.approx([6.0, 3.0, 3.0])


def test_splitter_fractions_that_do_not_add_up_are_refused():
    _, run, st, bl = solve(splitter_model(split_fraction_1=0.7, split_fraction_2=0.7))
    assert bl["2"].status == "failed" and "W-OVERSPEC" in codes(run)


def test_missing_and_extra_specs_give_the_catalogue_warnings():
    _, run, _, bl = solve(chain(block("2", "heater", {})))
    assert bl["2"].status == "failed" and "W-MISSPEC" in codes(run)
    _, run, _, bl = solve(chain(block("2", "heater", {"outlet_temperature": 350.0, "duty": 1000.0})))
    assert bl["2"].status == "failed" and "W-OVERSPEC" in codes(run)


def test_source_without_a_flow_or_with_two_flows_is_refused():
    d = chain(block("2", "heater", {"outlet_temperature": 350.0}))
    d["streams"][0]["specs"].pop("flow_molar")
    _, run, _, bl = solve(d)
    assert bl["1"].status == "failed"
    d = chain(block("2", "heater", {"outlet_temperature": 350.0}))
    d["streams"][0]["specs"]["flow_mass"] = 0.5
    _, run, _, bl = solve(d)
    assert "W-OVERSPEC" in codes(run)


def test_unimplemented_unit_operation_is_flagged_not_guessed():
    blocks = [block("1", "source"), block("2", "sulfur_condenser"), block("3", "sink")]
    streams = [stream("1", ("1", "out"), ("2", "in"), **feed_specs(**Z)), stream("2", ("2", "out"), ("3", "in"))]
    _, run, _, bl = solve(model(blocks, streams, HC))
    assert bl["2"].status == "failed" and "E-NOTIMPL" in codes(run)


def test_r11_flash_pairs_std_liq_vol_and_component_flows():
    # Reference TP stream to get exact H and S
    _, run0, st0, _ = solve(chain(block("2", "heater", {"outlet_temperature": 330.0}), T=320.0, P=8e5))
    assert run0.converged
    s_ref = st0["1"]
    H_ref, S_ref = float(s_ref.extra["enthalpy_molar"]), float(s_ref.extra["entropy_molar"])

    # PH, PS, TH, TS flash pairs should all recover T=320 K, P=8e5 Pa
    for pair in (
        {"pressure": 8e5, "enthalpy": H_ref},
        {"pressure": 8e5, "entropy": S_ref},
        {"temperature": 320.0, "enthalpy": H_ref},
        {"temperature": 320.0, "entropy": S_ref},
    ):
        d = model(
            [block("1", "source"), block("2", "sink")],
            [stream("1", ("1", "out"), ("2", "in"), flow_molar=1.0, composition=Z, **pair)],
            HC,
        )
        _, run, st, _ = solve(d)
        assert run.converged, run.warnings
        assert st["1"].T == pytest.approx(320.0, abs=0.05)
        assert st["1"].P == pytest.approx(8e5, rel=1e-3)

    # Over-spec guard on 3 intensive specs
    d_over = model(
        [block("1", "source"), block("2", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), T=320.0, P=8e5, enthalpy=H_ref, flow_molar=1.0, composition=Z)],
        HC,
    )
    _, run_over, _, _ = solve(d_over)
    assert "W-OVERSPEC" in codes(run_over)

    # Std liquid volume basis + std_liquid_vol_flow
    d_vol = model(
        [block("1", "source"), block("2", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), T=300.0, P=5e5, std_liquid_vol_flow=1e-4, basis="std_liquid_volume", composition=Z)],
        HC,
    )
    _, run_vol, st_vol, _ = solve(d_vol)
    assert run_vol.converged and st_vol["1"].molar_flow > 0.5

    # Component flows Mode B (no total flow) + conflict guard when total flow is also given
    d_cf = model(
        [block("1", "source"), block("2", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), T=300.0, P=5e5, component_flows=Z)],
        HC,
    )
    _, run_cf, st_cf, _ = solve(d_cf)
    assert run_cf.converged and st_cf["1"].molar_flow == pytest.approx(1.0)

    d_cf_over = model(
        [block("1", "source"), block("2", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), T=300.0, P=5e5, flow_molar=1.0, component_flows=Z)],
        HC,
    )
    _, run_cf_over, _, _ = solve(d_cf_over)
    assert "W-OVERSPEC" in codes(run_cf_over)


def test_separator_2phase_vertical_defaults_to_adiabatic_zero_dp():
    op = block("2", "separator_2phase_vertical", {})
    _, run, st, bl = solve(chain(op, n_out=2, T=320.0, P=1e6))
    assert run.converged and bl["2"].status == "solved"
    assert st["2"].P == pytest.approx(1e6) and st["3"].P == pytest.approx(1e6)
    assert st["2"].molar_flow + st["3"].molar_flow == pytest.approx(10.0)
