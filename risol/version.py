"""The one place that says which RiSol this is (the launcher, ``risol --version``, the results files and the docs read it here)."""

VERSION = "0.3.0"  # engine stage E3 (E1 flash and blocks, E2 columns, E3 packages / speciation / exchanger)
STAGE = "E3"

# The frozen contract with FlowDraft (spec section 10.10, round 3d).
CONTRACT = {
    "models": ["flowdraft-model v1", "risol-model v2"],
    "results": ["flowdraft-results v1", "risol-results v2"],
    "events": "NDJSON on stdout (solve.*), control on stdin: abort, pause, continue",
    "exit codes": "0 finished, 2 bad input, 3 crash (launcher only: 9 = RiSol could not be started)",
}
