$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PowerMlPython = $env:GRIDML_POWER_ML_PYTHON
if (-not $PowerMlPython) {
    $PowerMlPython = Join-Path $env:USERPROFILE '.conda\envs\power-ml\python.exe'
}
if (-not (Test-Path -LiteralPath $PowerMlPython -PathType Leaf)) {
    throw 'Cannot find power-ml Python. Set GRIDML_POWER_ML_PYTHON to its full path.'
}
& $PowerMlPython -c "import torch; assert torch.__version__ == '2.14.1+cu126', torch.__version__"
if ($LASTEXITCODE -ne 0) { throw 'The project lock expects power-ml with torch 2.14.1+cu126.' }

$BootstrapDir = Join-Path $ProjectRoot '.workspace\bootstrap'
New-Item -ItemType Directory -Path $BootstrapDir -Force | Out-Null
$Requirements = Join-Path $BootstrapDir 'lock-projection.txt'
$Target = Join-Path $ProjectRoot '.gridml-deps'
Push-Location -LiteralPath $ProjectRoot
try {
    uv export --locked --python $PowerMlPython --extra io --extra dev --no-emit-project --no-emit-package torch --output-file $Requirements --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Could not export the project lock.' }
    uv pip install --python $PowerMlPython --target $Target --no-deps --require-hashes -r $Requirements
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the project-local dependencies.' }
} finally {
    Pop-Location
}
