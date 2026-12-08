# RiSol engine

The steady-state process simulation engine behind the [RiSol app](https://github.com/natsirhp/risol-app). It is a separate Python program:
it reads a flowsheet model exported by the app, solves it, and writes a results file that the app shows on the
diagram. It can also be run on its own from the command line.

Every constant comes from a cited source; none is typed in from memory. Methods are public ones from the literature.

## What it solves

- **Blocks.** Feed and product streams, mixer, splitter, component splitter, valve and control valve, pump,
  compressor, expander and multistage compressor, heater, cooler, air cooler, two-side and multi-stream heat
  exchangers, two- and three-phase flash, pipe segment, orifice meter, saturator, recycles and logic blocks
  (specifier, calculator, solver).
- **Distillation columns.** Rigorous stage-by-stage solution (Naphtali–Sandholm) with a condenser and reboiler, and
  distillate-rate, reflux-ratio and duty specs. When a feed is too hot for the specs, the engine explains why instead
  of failing quietly.
- **Reactors.** Conversion, equilibrium, Gibbs, CSTR and PFR, plus simplified refinery units.
- **Property packages.** Peng–Robinson, SRK and NRTL. The amine and sour-water packages are declared but not run,
  because their constants are not in the data library yet.
- **Oils.** Pseudo-components from an assay: Riazi–Daubert MW, Lee–Kesler or Twu Tc/Pc, Kesler–Lee ω and ideal-gas
  Cp, Rackett Z, and ASTM D86 → TBP conversion.
- **Studies.** A scenario tool for sweeps and case tables, and an optimiser.

## Example study

[studies/r27_column_study.md](studies/r27_column_study.md) runs a simple oil column (a synthetic crude cut into 16 to
48 pseudo-components, 20 stages) across the number of cuts, distillate rate, reflux, feed temperature, stages and
D86 vs TBP input. In short: 16 cuts are enough for duties and the cut point, but product overlap needs 32 or more.

## Run

```
python -m risol solve MODEL.json RESULTS.json [--events ndjson]
python -m risol check MODEL.json
python -m pytest tests -q
```

Python 3.12 with `thermo`, `chemicals`, `numpy`, `scipy` and `PyYAML`; the tests also use `jsonschema`, `pytest` and
`CoolProp` (see `requirements.txt`).

The engine reads component constants and correlation coefficients from a separate data library. That library is not
in this repository, so most solves and tests will not run from this repository alone. The code and the study results
can still be read.

[DEVELOPER.md](DEVELOPER.md) has the launcher, exit codes, the event stream, units, column and scenario options, and
the list of sources.

## Repository layout

| Folder | Contents |
| --- | --- |
| `risol/` | the engine: blocks, column, flash, reactors, property packages, units |
| `tests/` | pytest suite |
| `contract/` | model and results schemas and reference results |
| `studies/` | column studies with their results and reports |
| `validation/` | validation against published cases |
| `bin/` | Windows launcher |

## Status

A personal project, still in progress. Nothing here has been validated for design work. Don't use the results for
real equipment without checking them against an established simulator.

## Licence

Copyright © 2026. All rights reserved. The code is published so that others can read it. No licence is granted to
copy, modify or redistribute it. Issues are welcome; pull requests are not accepted.
