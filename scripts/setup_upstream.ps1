$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$dependency = Join-Path $repoRoot 'third_party/DB'
$revision = '65ca77a0bcfbd7114b916cf8a1e9ca85114286ce'
if (-not (Test-Path (Join-Path $dependency '.git'))) {
    git clone https://github.com/MhLiao/DB $dependency
    if ($LASTEXITCODE -ne 0) { throw 'Dependency clone failed' }
}
git -C $dependency checkout $revision
if ($LASTEXITCODE -ne 0) { throw 'Dependency revision checkout failed' }
$compatibilityPatch = Join-Path $PSScriptRoot 'upstream_numpy.patch'
git -C $dependency apply --unidiff-zero --reverse --check $compatibilityPatch 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Output 'NumPy compatibility patch already applied.'
} else {
    git -C $dependency apply --unidiff-zero --check $compatibilityPatch
    if ($LASTEXITCODE -ne 0) { throw 'Dependency patch precondition failed' }
    git -C $dependency apply --unidiff-zero $compatibilityPatch
    if ($LASTEXITCODE -ne 0) { throw 'Dependency patch failed' }
}
Write-Output 'External DB dependency ready. Install requirements.txt next.'
Write-Output 'See third_party/README.md for torchvision DCN and optional native DCN build instructions.'
