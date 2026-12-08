"""Tests for E3b (Sour Water) and E3c (MDEA stage 1) reactive packages."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from risol import package_factory, reactive, simdata  # noqa: E402
from risol.simdata import find_component  # noqa: E402
from helpers import block, feed_specs, model, solve, stream  # noqa: E402


def test_e3b_sourwater_constants_and_25c_crosscheck():
    params, notes = reactive._load_sourwater_table()
    assert not notes
    T = 298.15
    pk_nh3 = -reactive._kawazuishi_val(params, "NH3 + H2O = NH4+ + OH-", "A", T) / math.log(10)
    pk_co2 = -reactive._kawazuishi_val(params, "CO2 + H2O = HCO3- + H+", "A", T) / math.log(10)
    pk_h2s = -reactive._kawazuishi_val(params, "H2S = HS- + H+", "A", T) / math.log(10)
    assert abs(pk_nh3 - 4.766) < 0.01
    assert abs(pk_co2 - 6.354) < 0.01
    assert abs(pk_h2s - 7.023) < 0.01

    h_co2 = math.exp(reactive._kawazuishi_val(params, "CO2 Henry", "B", T))
    assert abs(1.0 / h_co2 - 0.0331) < 0.002  # NIST 0.034 mol/(kg*bar)


def test_e3b_sourwater_flash_stripper_and_scrubber():
    comps = [find_component("water"), find_component("ammonia"), find_component("hydrogen_sulfide")]
    pkg = package_factory.make_package(comps, "Sour Water (NH3-H2S-H2O)")
    assert isinstance(pkg, reactive.SourWaterPackage)
    assert not pkg.approximate

    st = pkg.flash_tp(373.15, 1.5e5, [0.95, 0.03, 0.02])
    assert 0.0 < st.VF < 1.0

    # Sour-water stripper using E2 column
    col_cfg = {
        "stages": 6,
        "condenser": "total",
        "reboiler": True,
        "pressure": {"condenser": 1.5e5, "stage_drop": 1000.0},
        "feeds": [{"stage": 2}],
        "specs": [
            {"kind": "reflux_ratio", "value": 1.0},
            {"kind": "distillate_rate", "value": 8.0},
        ],
    }
    col = block("b2", "column")
    col["column"] = col_cfg
    d = model(
        [block("b1", "source"), col, block("b3", "sink"), block("b4", "sink")],
        [
            stream("s1", ("b1", "out"), ("b2", "feed.1"), **feed_specs(T=380.0, P=2.0e5, mol=100.0, water=0.94, ammonia=0.03, hydrogen_sulfide=0.03)),
            stream("s2", ("b2", "overhead"), ("b3", "in")),
            stream("s3", ("b2", "bottoms"), ("b4", "in")),
        ],
        ("water", "ammonia", "hydrogen_sulfide"),
    )
    _, run, streams, _ = solve(d, package="Sour Water (NH3-H2S-H2O)")
    assert run.converged, run.warnings
    assert streams["s3"].composition["water"] > 0.97

    # NH3 scrubber using E2 column (absorber: no condenser, no reboiler)
    col_s = block("col", "column")
    col_s["column"] = {
        "stages": 6,
        "condenser": "none",
        "reboiler": False,
        "pressure": {"condenser": 1.05e5, "stage_drop": 500.0},
        "feeds": [{"stage": 6}, {"stage": 1}],
        "specs": [],
    }
    d_scrub = model(
        [block("g_in", "source"), block("w_in", "source"), col_s, block("g_out", "sink"), block("l_out", "sink")],
        [
            stream("sw", ("w_in", "out"), ("col", "feed.1"), **feed_specs(T=298.15, P=1.2e5, mol=80.0, water=1.0, ammonia=0.0, nitrogen=0.0)),
            stream("sg", ("g_in", "out"), ("col", "feed.2"), **feed_specs(T=303.15, P=1.2e5, mol=40.0, water=0.02, ammonia=0.08, nitrogen=0.90)),
            stream("so", ("col", "overhead"), ("g_out", "in")),
            stream("sb", ("col", "bottoms"), ("l_out", "in")),
        ],
        ("water", "ammonia", "nitrogen"),
    )
    _, run_sc, streams_sc, _ = solve(d_scrub, package="Sour Water (NH3-H2S-H2O)")
    assert run_sc.converged, run_sc.warnings
    assert streams_sc["so"].composition["nitrogen"] > 0.90


def test_e3c_mdea_huttenhuis_and_absorber_regenerator_recycle():
    comps = [find_component("water"), find_component("mdea"), find_component("carbon_dioxide"), find_component("hydrogen_sulfide"), find_component("methane")]
    pkg = package_factory.make_package(comps, "Amine - MDEA (equilibrium)")
    assert isinstance(pkg, reactive.MdeaAminePackage)
    assert pkg.approximate  # heat_of_absorption.csv is empty

    # Check against Huttenhuis (2007) CO2 VLE points: partial pressure increases with loading
    vle_path = simdata.root() / "literature" / "amine" / "vle_points" / "mdea_co2_huttenhuis2007.csv"
    with vle_path.open("r", encoding="utf-8") as fh:
        pts = list(csv.DictReader(fh))
    assert len(pts) >= 4
    p_prev = 0.0
    for row in sorted(pts[:5], key=lambda r: float(r["loading_co2"])):
        t_k = float(row["t_k"])
        alpha = float(row["loading_co2"])
        n_mdea = 0.075
        n_co2 = alpha * n_mdea
        n_w = 1.0 - n_mdea - n_co2
        x = [n_w, n_mdea, n_co2, 0.0, 0.0]
        lnphi, _, _ = pkg.phase_props("liquid", t_k, 1.0e5, x)
        p_co2_est = math.exp(lnphi[2]) * (n_co2 / sum(x)) * 1.0e5
        assert p_co2_est >= p_prev
        p_prev = p_co2_est

    # Absorber + Regenerator loop with Recycle block
    abs_blk = block("abs", "column")
    abs_blk["column"] = {
        "stages": 5,
        "condenser": "none",
        "reboiler": False,
        "pressure": {"condenser": 30.0e5, "stage_drop": 1000.0},
        "feeds": [{"stage": 5}, {"stage": 1}],
        "specs": [],
    }
    reg_blk = block("regen", "column")
    reg_blk["column"] = {
        "stages": 5,
        "condenser": "partial",
        "reboiler": True,
        "pressure": {"condenser": 1.8e5, "stage_drop": 1000.0},
        "feeds": [{"stage": 2}],
        "specs": [{"kind": "reflux_ratio", "value": 1.0}, {"kind": "distillate_rate", "value": 2.0}],
    }
    d = model(
        [
            block("gas_src", "source"),
            block("lean_src", "source"),
            block("mix", "mixer"),
            abs_blk,
            block("sweet", "sink"),
            block("valve", "valve", {"outlet_pressure": 2.0e5}),
            reg_blk,
            block("acid", "sink"),
            block("pump", "pump", {"outlet_pressure": 30.0e5}),
            block("cool", "heater", {"outlet_temperature": 313.15}),
            block("split", "splitter", {"split_fraction": 0.8}),
            block("purge", "sink"),
            block("rec", "recycle"),
        ],
        [
            stream("s_gas", ("gas_src", "out"), ("abs", "feed.2"), **feed_specs(T=313.15, P=30.0e5, mol=25.0, water=0.0, mdea=0.0, carbon_dioxide=0.04, hydrogen_sulfide=0.01, methane=0.95)),
            stream("s_lean_seed", ("lean_src", "out"), ("mix", "in.1"), **feed_specs(T=313.15, P=30.0e5, mol=10.0, water=0.92, mdea=0.08, carbon_dioxide=0.0, hydrogen_sulfide=0.0, methane=0.0)),
            stream("s_lean_abs", ("mix", "out"), ("abs", "feed.1")),
            stream("s_sweet", ("abs", "overhead"), ("sweet", "in")),
            stream("s_rich", ("abs", "bottoms"), ("valve", "in")),
            stream("s_rich_lp", ("valve", "out"), ("regen", "feed.1")),
            stream("s_acid", ("regen", "overhead"), ("acid", "in")),
            stream("s_lean_hot", ("regen", "bottoms"), ("pump", "in")),
            stream("s_lean_hp", ("pump", "out"), ("cool", "in")),
            stream("s_lean_cold", ("cool", "out"), ("split", "in")),
            stream("s_lean_to_rec", ("split", "out.1"), ("rec", "in")),
            stream("s_purge", ("split", "out.2"), ("purge", "in")),
            stream("s_lean_rcy", ("rec", "out"), ("mix", "in.2")),
        ],
        ("water", "mdea", "carbon_dioxide", "hydrogen_sulfide", "methane"),
    )
    _, run_m, streams_m, _ = solve(d, package="Amine - MDEA (equilibrium)")
    assert run_m.converged, run_m.warnings
    assert streams_m["s_sweet"].composition["methane"] > 0.90
