param(
    [string]$Preset,
    [ValidateSet('', 'notify', 'stable', 'main', 'off')]
    [string]$AutoUpdate = ''
)
$ErrorActionPreference = 'Stop'
$entry = Join-Path $PSScriptRoot 'aox.ps1'
foreach ($command in @('self-check', 'sync', 'setup', 'doctor')) {
    $options = @($command)
    if ($command -eq 'sync') { $options += '--apply' }
    & $entry @options
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($command -eq 'sync' -and $Preset) {
        & $entry preset apply $Preset
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
if ($AutoUpdate) {
    $AutoUpdate = $AutoUpdate.ToLowerInvariant()
    & $entry config auto-update $AutoUpdate
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($AutoUpdate -eq 'stable' -or $AutoUpdate -eq 'main') {
        & $entry update --install-schedule
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
exit 0
