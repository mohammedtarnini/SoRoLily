param(
    [string]$JuliaExecutable,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$projectDirectory = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$builderEntry = Join-Path $PSScriptRoot 'build_body.jl'

if (-not $JuliaExecutable) {
    $juliaCommand = Get-Command julia -ErrorAction SilentlyContinue
    if ($juliaCommand) {
        $JuliaExecutable = $juliaCommand.Source
    } else {
        $juliaupDirectory = Join-Path $env:USERPROFILE '.julia/juliaup'
        $configuration = Get-Content -LiteralPath (Join-Path $juliaupDirectory 'juliaup.json') -Raw | ConvertFrom-Json
        $installedVersion = $configuration.InstalledChannels.($configuration.Default).Version
        $relativeDirectory = $configuration.InstalledVersions.($installedVersion).Path
        $JuliaExecutable = Join-Path (Join-Path $juliaupDirectory $relativeDirectory) 'bin/julia.exe'
    }
}

if (-not (Test-Path -LiteralPath $JuliaExecutable -PathType Leaf)) {
    throw 'Julia was not found. Supply -JuliaExecutable with the path to julia.exe.'
}
if ($CheckOnly) {
    [PSCustomObject]@{ Julia = $JuliaExecutable; Project = $projectDirectory; Entry = $builderEntry }
    return
}

Push-Location -LiteralPath $projectDirectory
try {
    & $JuliaExecutable "--project=$projectDirectory" $builderEntry
    if ($LASTEXITCODE -ne 0) { throw "Body editor exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
