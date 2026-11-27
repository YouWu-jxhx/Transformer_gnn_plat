$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PowerMlPython = $env:GRIDML_POWER_ML_PYTHON
if (-not $PowerMlPython) {
    $PowerMlPython = Join-Path $env:USERPROFILE '.conda\envs\power-ml\python.exe'
}
if (-not (Test-Path -LiteralPath $PowerMlPython -PathType Leaf)) {
    throw 'Cannot find power-ml Python. Set GRIDML_POWER_ML_PYTHON to its full path.'
}
$PreviousPythonPath = $env:PYTHONPATH
$PreviousNoUserSite = $env:PYTHONNOUSERSITE
try {
    $env:PYTHONPATH = @((Join-Path $ProjectRoot 'src'), (Join-Path $ProjectRoot '.gridml-deps')) -join [IO.Path]::PathSeparator
    $env:PYTHONNOUSERSITE = '1'
    & $PowerMlPython @args
    $PowerMlExitCode = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $PreviousPythonPath
    $env:PYTHONNOUSERSITE = $PreviousNoUserSite
}
exit $PowerMlExitCode
