# Build the patched Strata Q4 Lite backend natively on Windows (CUDA + MSVC).
#   powershell -ExecutionPolicy Bypass -File tools\build-backend.ps1 -Arch 86
# Needs Git, CMake 3.24+, Visual Studio 2022 (or Build Tools) with the C++ workload, and the CUDA toolkit.
# Arch: RTX 30 = 86, RTX 40 = 89, RTX 50 = 120, RTX 20 / GTX 16 = 75, GTX 10 (Pascal) = 61.
# CUDA 13 dropped Pascal, so a GTX 10 card needs a CUDA 12.x toolkit.
param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9]+(;[0-9]+)*$')][string]$Arch,
    [string]$Source = $env:BLYAT_STRATA_SOURCE,
    [int]$Jobs = [Environment]::ProcessorCount
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$revision = '50b4006c2f4fa52f0f0af52477f6b39ab9dee65f'
if (-not $Source) { $Source = Join-Path $root '.strata-source' }
$patch = Join-Path $root 'backend\strata.patch'
$build = Join-Path $root 'build\strata-cuda'

function Invoke-Native {
    & $args[0] @($args | Select-Object -Skip 1)
    if ($LASTEXITCODE -ne 0) { throw "$($args -join ' ') failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $Source)) {
    Invoke-Native git init -q $Source
    # The patch has LF line endings. Keep the checkout byte-identical to upstream so it applies.
    Invoke-Native git -C $Source config core.autocrlf false
    Invoke-Native git -C $Source fetch --depth 1 https://github.com/aiordanescu/Strata.git $revision
    Invoke-Native git -C $Source checkout --detach FETCH_HEAD
}
$head = (& git -C $Source rev-parse HEAD).Trim()
if ($head -ne $revision) { throw "Expected Strata checkout at $revision in $Source, found $head" }

& git -C $Source apply --check $patch 2>$null
if ($LASTEXITCODE -eq 0) {
    Invoke-Native git -C $Source apply $patch
} else {
    # Already applied: the reverse must apply cleanly, otherwise the tree has other edits.
    Invoke-Native git -C $Source apply --reverse --check $patch
}

Invoke-Native cmake -S (Join-Path $Source 'engine\src\q4lite') -B $build `
    -DQ4LITE_HIP=OFF "-DQ4LITE_CUDA_ARCH=$Arch" -DQ4LITE_VENDORED_ZSTD=ON
Invoke-Native cmake --build $build --config Release --target strata-q4-lite --parallel $Jobs

$exe = Get-ChildItem -Path $build -Recurse -Filter 'strata-q4-lite.exe' | Select-Object -First 1
if (-not $exe) { throw "the build finished without strata-q4-lite.exe under $build" }
Write-Host "Backend: $($exe.FullName)"
