"""Builds the contract fixtures by driving the real FlowDraft over MCP (``flowdraft --mcp``), exactly as an agent would.

    python tools/make_fixture.py [--flowdraft PATH] [--out contract]

Writes ``feed-pump-heater-flash.model.json`` (the worked example, as FlowDraft exports it) and
``feed-pump-heater-flash-hc.model.json`` (the same flowsheet with light hydrocarbons, where the flash splits).
Needs a built FlowDraft (``app/target/debug/flowdraft.exe``). The saved diagrams are written next to the models.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = ROOT.parent / "app" / "target" / "debug" / "flowdraft.exe"


class Mcp:
    def __init__(self, exe: Path, allow: Path):
        self.p = subprocess.Popen([str(exe), "--mcp", "--allow-path", str(allow)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.n = 0
        self.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "risol-make-fixture", "version": "0"}})

    def rpc(self, method: str, params: dict) -> dict:
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        reply = json.loads(self.p.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def tool(self, name: str, **args):
        r = self.rpc("tools/call", {"name": name, "arguments": args})
        text = r["content"][0]["text"]
        if r.get("isError"):
            raise RuntimeError(f"{name}: {text}")
        return json.loads(text) if text else None

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


CASES = {
    # name: (components, feed composition, feed T, feed P, mass flow, pump outlet, heater outlet, flash P)
    "feed-pump-heater-flash": ([("water", "7732-18-5"), ("ethanol", "64-17-5")], {"water": 0.7, "ethanol": 0.3}, "25 °C", "1.01325 bar(a)", "1000 kg/h", "5 bar(g)", "80 °C", "1.5 bar(a)"),
    # a light-hydrocarbon variant whose flash really splits (cubic EOS are at home here; spec §10.6)
    "feed-pump-heater-flash-hc": ([("propane", "74-98-6"), ("butane", "106-97-8"), ("pentane", "109-66-0")], {"propane": 0.4, "butane": 0.35, "pentane": 0.25}, "15 °C", "10 bar(a)", "2000 kg/h", "20 bar(g)", "60 °C", "5 bar(a)"),
}


def build(m: Mcp, case: tuple) -> None:
    comps, z, t_feed, p_feed, flow, p_pump, t_heater, p_flash = case
    m.tool("new")
    m.tool("set_components", components=[{"id": c, "name": c.capitalize(), "cas": cas} for c, cas in comps])
    m.tool("add_block", stencil="process/feed", x=130, y=330, tag="Feed")
    m.tool("add_block", stencil="pid/centrifugal-pump", x=330, y=330, tag="P-101", unit_op={"params": {"outlet_pressure": p_pump, "efficiency": 0.75}})
    m.tool("add_block", stencil="pid/fired-heater", x=560, y=330, tag="E-101", unit_op={"params": {"outlet_temperature": t_heater, "duty": {"calculated": True, "unit": "kW"}}})
    m.tool("add_block", stencil="pid/vertical-drum", x=830, y=330, tag="V-101", unit_op={"params": {"pressure": p_flash, "duty": "0 kW"}})
    m.tool("add_block", stencil="process/product", x=830, y=120, tag="Vapour")
    m.tool("add_block", stencil="process/product", x=830, y=590, tag="Liquid")
    m.tool("add_stream", **{"from": {"block": "Feed", "port": "out"}, "to": {"block": "P-101", "port": "suction"}, "specs": {"temperature": t_feed, "pressure": p_feed, "mass_flow": flow, "composition": z}})
    m.tool("add_stream", **{"from": {"block": "P-101", "port": "discharge"}, "to": {"block": "E-101", "port": "inlet"}})
    m.tool("add_stream", **{"from": {"block": "E-101", "port": "outlet"}, "to": {"block": "V-101", "port": "feed"}})
    m.tool("add_stream", **{"from": {"block": "V-101", "port": "vapour"}, "to": {"block": "Vapour", "port": "in"}})
    m.tool("add_stream", **{"from": {"block": "V-101", "port": "liquid"}, "to": {"block": "Liquid", "port": "in"}})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowdraft", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--out", type=Path, default=ROOT / "contract")
    a = ap.parse_args()
    if not a.flowdraft.is_file():
        print(f"FlowDraft not found at {a.flowdraft}; build it first (cargo build in app/).", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="risol-fixture-"))
    try:
        m = Mcp(a.flowdraft, work)
        for name, case in CASES.items():
            build(m, case)
            chk = m.tool("check_flowsheet")
            assert chk["ok"], chk
            m.tool("export_model", path=f"{name}.model.json")
            m.tool("save", path=f"{name}.flowdraft.json")
            shutil.copy(work / f"{name}.model.json", a.out / f"{name}.model.json")
            shutil.copy(work / f"{name}.flowdraft.json", a.out / f"{name}.flowdraft.json")
            print("wrote", a.out / f"{name}.model.json")
        m.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
