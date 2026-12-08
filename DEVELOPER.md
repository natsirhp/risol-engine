# RiSol engine

The steady-state process engine behind FlowDraft. A separate Python program: it reads a model file exported by FlowDraft,
solves the flowsheet and writes a results file that FlowDraft imports and shows on the diagram. Original product, public
methods only, every number traceable to a source (see "Sources" below).

## Run RiSol (the launcher)

`bin\risol.cmd` (and `bin\risol.ps1` for PowerShell) starts the engine with the right Python, from any folder; relative file names are relative to the folder you call it from.

```
engine\bin\risol --version [--json]                   version, contract versions, property packages with status (implemented / declared)
engine\bin\risol run MODEL.json --out RESULTS.json    solve; add --events ndjson for events on stdout (abort on stdin: {"type":"abort"})
engine\bin\risol check MODEL.json [--json]            components, package, connections, degrees of freedom; nothing is solved
engine\bin\risol selftest                             solves Feed->Pump->Heater->Flash and a depropanizer, prints PASS / FAIL
```

* Which Python: the `RISOL_PYTHON` environment variable, else the line `RISOL_PYTHON=C:\path\to\python.exe` in `bin\risol.config` (shipped pointing at the
  SimData virtual environment, `C:\Claude\05_Code\SimData\.venv\Scripts\python.exe`; edit it if yours is elsewhere). If it is missing the launcher says so and exits with code 9.
* Exit codes of `run`: 0 finished (look at `run.converged` in the results), 2 bad input, 3 crash; 9 only from the launcher (RiSol could not be started).
  `check` exits 0 when the model has no errors and 2 when it has (or cannot be read); `selftest` exits 0 on PASS, 1 on FAIL.
* `risol solve MODEL RESULTS` (the E1 form) and `risol scenario` still work. The version string lives in `risol/version.py` only.
* The self-test compares with the committed reference results in `contract/`: it shows that this installation reproduces them, not that the physics is right.

## Run (the Python module)

Python 3.12 with `thermo`, `chemicals`, `numpy`, `scipy`, `PyYAML`; `jsonschema`, `pytest` and `CoolProp` for the tests.
The SimData virtual environment has all of them:

```
C:\Claude\05_Code\SimData\.venv\Scripts\python.exe -m risol solve MODEL.json RESULTS.json [--events ndjson]
        [--scope project|flowsheet|block --target BLOCK_ID] [--results-format flowdraft-v1|risol-v2]
```

* The data library is found through the `RISOL_SIMDATA` environment variable, otherwise `C:\Claude\05_Code\SimData`.
* Exit code `0` the run finished (look at `status` in the results: a flowsheet that cannot be solved still exits 0 and
  explains itself in `messages`), `2` the model file is missing or invalid, `3` the engine crashed (traceback on stderr).
* With `--events ndjson` one JSON event per line goes to stdout and control messages are read from stdin.

### Events (stdout, round 3d contract)

`solve.started`, `solve.block.started`, `solve.block.finished` (`status`, `evaluations`, `wallTimeMs`),
`solve.recycle.iteration` (`iteration`, `residual`), `solve.column.iteration` (E2), `solve.warning`, `solve.finished` (`converged`, `aborted`, `totalTimeMs`).
Control messages on stdin: `{"type":"abort"}` (the run stops at the next block and the partial results are written with
`aborted: true`), `{"type":"pause"}`, `{"type":"continue"}`.

### Formats

| Model in | Results out | Notes |
|---|---|---|
| `flowdraft-model` v1 (what FlowDraft exports today) | `flowdraft-results` v1 | `flowdraft --apply-results DIAGRAM.flowdraft.json RESULTS.json OUT.flowdraft.json` imports it |
| `risol-model` v2 (round 3d) | `risol-results` v2 | quantities as `{value, siValue, unit, state}`; `run` summary; `v1_to_v2` in `risol/convert.py` converts a v1 model |

JSON Schemas (draft-07) for the four formats are in `contract/schema/`; the tests validate the fixtures against them.
All engine numbers are SI (K, Pa, mol/s, J, W). Heat duty is positive into the process fluid; a cooler's `duty` spec is
the heat removed. The calorie in SimData is thermochemical (4.184 J).

## What it solves (E1)

Source, sink, mixer, splitter, recycle, heater, cooler, pump, valve, flash drum, column (E2), with recycle loops (tear streams chosen
automatically, Broyden secant acceleration) and a degree-of-freedom check driven by the spec rules in SimData
`catalog/unitops.yaml`. Everything else is reported as `E-NOTIMPL`, not guessed. The property package is Peng-Robinson or
SRK with Peneloux volume translation; it is a vapour-liquid package. Polar systems (water with organics) run with a
`W-RANGE` message and `approximate` statuses: cubic EOS with kij = 0 are a screening model there.

## Units (stage E2)

The engine computes in SI. Results in the `risol-results` v2 dialect show every value in the model's `unitSet` (`SI`,
`Metric`, `US`, or `Custom` = SI plus `customUnits`, a `{SimData quantity: unit}` object in the model; `Field` is also
available from the command line): each value is `{value, siValue, unit, state}` and `siValue` never changes.
`--unit-set Metric` overrides the model for one run. `flowdraft-results` v1 is always SI.
Units, factors and sets come from SimData SD-1. **Calorie**: SimData stores the thermochemical calorie (4.184 J); the model's
`environment.options.calorie` selects `"IT"` (4.1868 J, the default, what PFD duties use) or `"thermochemical"` for every
calorie-based unit (`cal`, `kcal`, `Gcal`, `kcal/h` ...). Btu, kJ and W are not affected.

## Columns (stage E2)

`unitOp` / kind `column` (distillation, absorber, reboiled absorber, stripper). Settings are in a `column` object on the block
(SI numbers, stages counted from 1 at the top; the catalogue's flat parameters `stages`, `feed_stage`, `condenser_pressure`,
`reflux_ratio`, ... work too). The list of settings and specifications is SimData SD-18 (`catalog/column_settings.csv`).

```json
"column": {
  "stages": 20, "condenser": "total", "reboiler": true,
  "pressure": {"condenser": 1.6e6, "condenser_drop": 0, "stage_drop": 1000},
  "feeds": [{"stage": 10}],
  "side_draws": [{"stage": 14, "phase": "liquid", "rate": 12.0}],
  "pumparounds": [{"from": 6, "to": 3, "rate": 30.0, "duty": 250000.0}],
  "efficiency": 0.8,
  "specs": [{"kind": "overhead_purity", "component": "propane", "value": 0.92}, {"kind": "reflux_ratio", "value": 2.5}]
}
```

* `condenser`: `total` (liquid distillate), `partial` (vapour distillate) or `none`; `reboiler`: true / false. The number of
  specifications must equal the number of condensers and reboilers (zero for an absorber, one for a reboiled absorber or a
  stripper, two for a distillation column), otherwise `W-MISSPEC` / `W-OVERSPEC` with a message.
* Specifications: `reflux_ratio`, `reflux_rate`, `distillate_rate`, `condenser_duty`, `boilup_ratio`, `boilup_rate`,
  `bottoms_rate`, `reboiler_duty` (flow type: rows of a linear system) and `overhead_purity`, `distillate_recovery`,
  `top_temperature`, `bottoms_purity`, `bottoms_recovery`, `bottom_temperature` (composition type: Newton on a free flow).
* Feeds, side draws and the overhead / bottoms products connect to the ports `feed`, `overhead` (or `distillate`), `bottoms`
  and `side_draw`; several feeds are taken in stream id order. Pumparounds draw and return inside the column.
* Murphree vapour efficiency per stage (a number, a list, or `{default, stage: value}`); the first and last stage are
  equilibrium stages. Tray hydraulics hooks: each stage row carries volumetric vapour and liquid flows, densities and molecular
  weights; no sizing in E2.
* Results: the block's `stages` table (stage, T, P, L, V, x, y, efficiency, enthalpies, densities, volumetric flows),
  `condenser_duty` and `reboiler_duty` (heat added to the process fluid: the condenser's is negative), `pumparound_duty_k`,
  `reflux_ratio`, `boilup_ratio`, `material_error`, `energy_error`; `duty` is their sum.
* Failures give a message that says what to change: specifications that cannot be met ("could not meet overhead_purity = 0.99 ..."),
  feed stage outside the column, missing pressure, dependent specifications, a condenser specification without a condenser.
* Events: `solve.column.iteration` (`blockId`, `iteration`, `residual`, `temperatureChange`) after each outer iteration.
* Method: inside-out (Boston and Sullivan 1974): rigorous K-values and enthalpies from the EOS are fitted per stage as simple
  models in the outer loop; the inner loop solves component balances, bubble points and energy balances on the simple models
  (Anderson mixing on the temperature profile). The first outer iteration starts from constant molar overflow.
  Limits: vapour-liquid only (no water + organics), no three-phase stages, no rate-based stages, no column sizing.

## Scenario tool (stage E2)

```
python -m risol scenario MODEL.json --sweep "block:T-101.column.specs.1.value=2.5,3,4" --sweep "stream:1.T=330,350" \
        --output "stream:2.composition.propane" --output "block:T-101.reboiler_duty" --csv table.csv --json table.json
python -m risol scenario MODEL.json --cases cases.csv --csv table.csv        # one row of settings per case
```

Paths: `block:<id|tag>.<param>`, `block:<id|tag>.column.<a.b.0.c>`, `stream:<id|name>.<T|P|flow_molar|flow_mass|vapour_fraction>`,
`stream:<id|name>.composition.<component>`; values are SI numbers or numbers with a SimData unit (`"5 bar(g)"`).
Outputs use the same paths (`stream:2.T`, `block:T-101.duty`, `block:T-101.stages.5.T` ...). Several `--sweep` options give the
full grid; a failing case is a row with its status and first message. The table is CSV and JSON (`risol-scenarios` v1, schema in
`contract/schema`). Events: `scenario.started`, `scenario.case.started`, `scenario.case.finished`, `scenario.finished`;
`{"type":"abort"}` on stdin stops after the running case. Exit codes as for `solve`.

## Property packages (stage E3)

One table, `risol/packages.py`; `environment.propertyPackage` is resolved there and `risol/package_factory.make_package` builds it.

| Package | Status | Parameters |
|---|---|---|
| Peng-Robinson, SRK | implemented | SimData pure-component constants, ChemSep kij (PR) |
| NRTL (activity, ideal gas) | implemented | ChemSep binary parameters bundled with `thermo`; a pair without parameters is refused, never guessed. Closes the water + ethanol gap (azeotrope found) |
| Amine - MDEA (equilibrium), Sour Water (NH3-H2S-H2O) | **declared, not run** | constants not in SimData; a model that asks for them gets an `E-INPUT` error that says so |
| Electrolyte NRTL, PR Polar, GERG-2008 | declared | not implemented |

`risol/speciation.py` is the weak-electrolyte solver (true species from apparent amounts: a bracketed root of the charge balance in
the hydrogen-ion molality, optional Davies activity coefficients; pH, ionic strength, loading). It holds **no constants**; its tests
use closed-form cases (weak acid quadratic, Henderson-Hasselbalch, neutralisation). Davies: C. W. Davies, J. Chem. Soc. (1938) 2093.
NRTL: H. Renon, J. M. Prausnitz, AIChE J. 14 (1968) 135-144.

## Heat exchanger (stage E3)

`heat_exchanger` / `heat_exchanger_2side`: counter-current, hot side cooled, cold side heated, ports `hot_in`, `hot_out`, `cold_in`, `cold_out`.
Exactly one of `cold_outlet_temperature`, `duty`, `approach` (hot outlet minus cold inlet temperature) or `ua`; optional `hot_pressure_drop`, `cold_pressure_drop`.
Both sides use PH flashes with the model's package, so a side may boil or condense. The block checks the composite curves and fails with
"temperature cross" when the hot side would be colder than the cold side anywhere. `UA = integral dQ / (T_hot - T_cold)` (Simpson, 24 increments); the log-mean
estimate is reported as `lmtd` next to it.

## Sources added in E2

* Inside-out method: W. D. Boston, S. L. Sullivan, Can. J. Chem. Eng. 52 (1974) 52-63.
* Independent rigorous solution used for validation: L. M. Naphtali, D. P. Sandholm, AIChE J. 17 (1971) 148-153.
* Fenske's equation, M. R. Fenske, Ind. Eng. Chem. 24 (1932) 482-485 (validation).
* Anderson mixing, D. G. Anderson, J. ACM 12 (1965) 547-560 (inner loop acceleration).
* Murphree efficiency, E. V. Murphree, Ind. Eng. Chem. 17 (1925) 747-750.
* Calorie definitions: BIPM SI Brochure, 9th ed. (2019); ISO 80000-5.

## Sources

* Peng-Robinson EOS: D.-Y. Peng, D. B. Robinson, Ind. Eng. Chem. Fundam. 15 (1976) 59-64; alpha for omega > 0.49, Robinson and Peng (1978).
* SRK: G. Soave, Chem. Eng. Sci. 27 (1972) 1197-1203.
* Peneloux volume translation: A. Peneloux, E. Rauzy, R. Freze, Fluid Phase Equilib. 8 (1982) 7-23; shift from Z_RA after S. Jhaveri, G. Youngren, SPE Reservoir Eng. 3 (1988) 1033 (constants 0.50033 / 0.25969 for PR, 0.40768 / 0.29441 for SRK).
* Flash: Rachford and Rice, J. Pet. Technol. 4(10) (1952) 19 and 3; Michelsen, Fluid Phase Equilib. 9 (1982) 1-19 (stability) and 9 (1982) 21-40 (flash); negative flash window, Leibovici and Neoschil, Fluid Phase Equilib. 74 (1992) 303-308; Wilson K-values; GDEM-style extrapolation of successive substitution.
* Recycle: J. Wegstein, Commun. ACM 1 (1958) 9-13 (one variable); C. G. Broyden, Math. Comp. 19 (1965) 577-593 (the multivariable secant update used here); tear selection by Tarjan's strongly connected components (SIAM J. Comput. 1 (1972) 146-160).
* Pure-component constants (Tc, Pc, omega, Z_RA, dipole, MW): SimData `components/components.csv` (each row carries its own source); binary parameters: the ChemSep table bundled with `thermo` 0.6.1 (`kij.csv` in SimData is still schema-only).

## Layout

```
bin/          launcher: risol.cmd, risol.ps1, risol.config (stage 7.1)
risol/        engine package (contract, convert, units_si, simdata, thermo_pkg, packages, package_factory, speciation, flash_algo, blocks, column, dof, flowsheet, scenario, events, cli)
contract/     fixtures: flowsheet + model JSON (v1, v2) + expected results, schemas, README
tests/        pytest suite (193 tests, about 2 min)
tools/        make_fixture.py (drives FlowDraft's MCP server to export the models), make_expected.py
validation/   validate.py, validate_columns.py, naphtali_sandholm.py and the generated REPORT.md
```

Tests: `python -m pytest tests -q`. Validation report: `python validation/validate.py`.
