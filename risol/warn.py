"""Warning objects from SimData ``catalog/warnings.csv`` (SD-4) plus the engine's own codes (``E-*``)."""
from __future__ import annotations

from . import simdata
from .contract import Warning

ENGINE_CODES = {
    "E-NOTIMPL": ("error", "{object}: unit operation {property} is not implemented in this engine release"),
    "E-FLASH": ("error", "{object}: {property}"),
    "E-PACKAGE": ("warning", "{object}: property package {property} is not available; Peng-Robinson is used"),
    "E-KNOWNISSUE": ("info", "{object}: SimData known issue ({property}): {value}"),
    "E-ABORT": ("warning", "{object}: the run was aborted"),
    "E-SKIPPED": ("info", "{object}: not solved because {property}"),
    "E-INPUT": ("error", "{object}: {property}"),
    "E-COLUMN": ("error", "{object}: {property}"),
    "W-COLUMN": ("warning", "{object}: {property}"),
}


def make(code: str, obj: str, property: str = "", value: str = "", limit: str = "", target: str | None = None, message: str | None = None) -> Warning:
    table = simdata.warnings_table()
    if code in table:
        row = table[code]
        severity, template = row["severity"], row["message_template"]
    else:
        severity, template = ENGINE_CODES.get(code, ("warning", "{object}: {property}"))
    text = message or template.format(object=obj, property=property, value=value, limit=limit)
    return Warning(code, obj, text, severity, target)
