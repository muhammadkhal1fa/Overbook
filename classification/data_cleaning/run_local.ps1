$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "../..")).Path
$data = "F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv"
Push-Location $repoRoot
try {
    python (Join-Path $scriptDir "run_cleaning.py") --input $data --outdir (Join-Path $repoRoot "data/processed")
}
finally {
    Pop-Location
}
