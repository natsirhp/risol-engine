# RiSol launcher for PowerShell: same arguments as "python -m risol" (risol --version | run | check | selftest).
# Python: the RISOL_PYTHON environment variable, else the line  RISOL_PYTHON=C:\path\to\python.exe  in risol.config (next to this file).
# FlowDraft uses risol.cmd; use this one by hand. Exit code 9 = RiSol could not be started.
$bin = $PSScriptRoot
$engine = (Resolve-Path (Join-Path $bin "..")).Path
$py = $env:RISOL_PYTHON
if (-not $py) {
    $cfg = Join-Path $bin "risol.config"
    if (Test-Path -LiteralPath $cfg) {
        foreach ($line in Get-Content -LiteralPath $cfg) {
            $t = $line.Trim()
            if ($t.StartsWith("#") -or -not $t.Contains("=")) { continue }
            $k, $v = $t.Split("=", 2)
            if ($k.Trim() -ieq "RISOL_PYTHON") { $py = $v.Trim() }
        }
    }
}
if (-not $py) {
    [Console]::Error.WriteLine("risol: no Python is configured. Set RISOL_PYTHON, or put the line RISOL_PYTHON=C:\path\to\python.exe in $bin\risol.config.")
    exit 9
}
if (-not (Test-Path -LiteralPath $py)) {
    [Console]::Error.WriteLine("risol: the configured Python was not found: $py")
    exit 9
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$engine;$($env:PYTHONPATH)" } else { $engine }
& $py -P -m risol @args
exit $LASTEXITCODE
