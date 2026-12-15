$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$entry = Join-Path $PSScriptRoot '../engine/cli.py'
foreach ($name in @('py', 'python', 'python3')) {
    $program = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $program) { continue }
    $options = @('-B', '-X', 'utf8')
    if ($name -eq 'py') { $options = @('-3') + $options }
    & $program.Source @options -c 'import sys; sys.exit(sys.version_info < (3, 10))'
    if ($LASTEXITCODE -eq 0) {
        & $program.Source @options $entry @args
        exit $LASTEXITCODE
    }
}
throw 'AOX requires Python 3.10 or later.'
