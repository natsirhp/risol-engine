"""R24-A: messages follow the unit set; "Field (default)" reaches the engine as Custom with the core units."""
from risol.units_si import UnitSet

FIELD = {"temperature": "°C", "pressure": "kg/cm²(g)", "mass_flow": "kg/h", "molar_flow": "kmol/h", "energy_rate": "kW", "power": "kW"}


def test_field_default_core_units_are_known():
    u = UnitSet("Custom", FIELD)
    assert u.unit("pressure") == "kg/cm²(g)"
    x, unit = u.show(25e5, "pressure")
    assert unit == "kg/cm²(g)" and abs(x - 24.4597) < 1e-4


def test_messages_are_localised():
    u = UnitSet("Custom", FIELD)
    assert u.localise("duty 10005.9 W") == "duty 10.01 kW"
    assert u.localise("inlet (350.00 K)") == "inlet (76.85 °C)"
    assert u.localise("colder by 3.20 K") == "colder by 3.20 K"  # a difference stays in K
    assert u.localise("pressure 10 bar") == "pressure 9.164 kg/cm²(g)"
    assert u.localise("pressure drop 0.5 bar") == "pressure drop 0.5099 kg/cm²"  # no gauge offset
    assert u.localise("UA = 1200 W/K") == "UA = 1200 W/K"
    assert u.localise("flow 1.25 kg/s") == "flow 4500 kg/h"


def test_si_text_is_unchanged():
    assert UnitSet("SI").localise("350 K, 10 bar, 5 W") == "350 K, 10 bar, 5 W"
