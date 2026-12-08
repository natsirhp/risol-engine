"""R26: assay pseudo-components travel in the model and solve like components (SimData pseudo_proxy method)."""
import pytest

from tests.test_r17_logic import _p, solve


def test_pseudo_components_solve_in_a_heater():
    comps = [
        {"id": "crude_pc01", "name": "Crude 0-50 %", "pseudo": {"assay": "Crude", "tb_k": 383.4, "sg": 0.85, "mw": 92.1384,
                                                               "tc_k": 591.75, "pc_pa": 4126300.0, "omega": 0.2657, "proxy": "toluene",
                                                               "vol_from": 0, "vol_to": 50}},
        {"id": "propane", "name": "propane"},
        {"id": "crude_pc02", "name": "Crude 50-100 %", "pseudo": {"assay": "Crude", "tb_k": 505.0, "sg": 0.85, "mw": 184.361,
                                                                 "tc_k": 675.0, "pc_pa": 1680000.0, "omega": 0.623, "proxy": "tridecane",
                                                                 "vol_from": 50, "vol_to": 100}},
    ]
    doc = {
        "format": "risol-model", "version": 2, "components": comps,
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "F1", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "E1", "unitOp": "heater", "params": {"outlet_temperature": _p(450.0, "K")}},
            {"id": "3", "tag": "P1", "unitOp": "sink", "params": {}},
        ],
        "streams": [
            {"id": "10", "name": "1", "role": "material", "from": {"block": "1", "port": "outlet"}, "to": {"block": "2", "port": "inlet"},
             "spec": {"temperature": _p(300.0, "K"), "pressure": _p(5e5, "Pa"), "molarFlow": _p(1.0, "mol/s"),
                      "composition": {"crude_pc01": 0.5, "propane": 0.1, "crude_pc02": 0.4}}},
            {"id": "11", "name": "2", "role": "material", "from": {"block": "2", "port": "outlet"}, "to": {"block": "3", "port": "inlet"}},
        ],
    }
    _, run, st, _ = solve(doc)
    assert st["11"].T == pytest.approx(450.0, abs=1e-3), run.warnings
    assert st["11"].molar_flow == pytest.approx(1.0, rel=1e-9)


def test_assay_cuts_split_in_a_column():
    """Eight sourced-correlation cuts through a 20-stage column: converges, cut point follows the distillate rate."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "studies"))
    import r26_pseudo_column as study

    cs = study.cuts()
    run, st, bl = study.run_case(cs, 40.0, 1.5)
    assert run.converged and bl["2"].status == "solved", [w.message for w in run.warnings]
    assert st["20"].molar_flow == pytest.approx(40.0, rel=1e-6)
    lightest, heaviest = cs[0]["id"], cs[-1]["id"]
    assert st["20"].composition[lightest] > 0.6 and st["21"].composition.get(lightest, 0.0) < 1e-3
    assert st["20"].composition.get(heaviest, 0.0) < 1e-6


def test_pseudo_cp_and_rackett_z_replace_the_proxy_values():
    """R26c: a pseudo with cp_a/b/c and zra uses its own ideal-gas Cp polynomial and Rackett Z, not the proxy's."""
    from risol import simdata

    p = {"assay": "X", "tb_k": 450.0, "sg": 0.78, "mw": 140.0, "tc_k": 640.0, "pc_pa": 2.4e6, "omega": 0.45,
         "proxy": "decane", "vol_from": 0, "vol_to": 0, "zra": 0.2511, "cp_a": -5.0, "cp_b": 0.8, "cp_c": -3.0e-4}
    c = simdata.pseudo_component({"id": "x_pc", "name": "x", "pseudo": p})
    assert c.zra == pytest.approx(0.2511)
    assert c.cp_ig_abc == (-5.0, 0.8, -3.0e-4)


def test_pseudo_cp_polynomial_is_what_thermo_uses():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "studies"))
    import r26_pseudo_column as study
    from risol import simdata, thermo_pkg

    c0 = study.cuts()[2]
    comp = simdata.pseudo_component({"id": c0["id"], "name": c0["name"], "pseudo": c0["pseudo"]})
    pkg = thermo_pkg.PropertyPackage([comp], "Peng-Robinson")
    a, b, cc = comp.cp_ig_abc
    T = 500.0
    got = pkg.cp_gases[0].T_dependent_property(T)
    assert got == pytest.approx(a + b * T + cc * T * T, rel=1e-9)


def test_hot_feed_infeasibility_is_explained():
    """R26c: a hot feed that brings more vapour than the reflux/distillate specs can take is refused with the cause."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "studies"))
    import r26_pseudo_column as study

    run, st, bl = study.run_case(study.cuts(), 25.0, 2.0, feed_T=450.0)
    assert bl["2"].status != "solved"
    msgs = " ".join(w.message for w in run.warnings)
    assert "vapour below the feed would be negative" in msgs and "raise the reflux ratio" in msgs, msgs


def test_twu_cuts_also_split():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "studies"))
    import r26_pseudo_column as study

    run, st, bl = study.run_case(study.cuts("twu"), 40.0, 1.5)
    assert run.converged and bl["2"].status == "solved", [w.message for w in run.warnings]
