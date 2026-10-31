# Ship the code to the machine that runs it.
#
# The author's split, 2026-10-29: this PC is for development, the Server is
# the one that thinks.  So the two need a channel that carries code and only
# code - and the important word is *only*.
#
#   ships      main.py, core\, uplink_config.py, configs\, requirements.txt,
#              memory_report.py (the operator reads it on the server, and a
#              report that lies about ages is the bug it just fixed)
#   never      data\   - that is the live memory.  Copying this PC's copy
#                        over it would replace an afternoon of the bot's life
#                        with a frozen snapshot from before it moved, and the
#                        bot would have no way to tell.  It is not a merge
#                        problem, it is a "there is exactly one brain"
#                        problem (IO-6).
#   never      configs\control.json - the operator's secret.  Each machine
#                        makes its own on first start, so a token that can
#                        stop the bot does not travel between machines.
#   never      host.log, __pycache__
#
# It does not restart anything.  A running Python process has already
# imported what it imported; new files on disk take effect at the next start,
# and starting it is the author's call, not a deploy script's.
#
# Usage:
#   .\deploy.ps1                 ship to the address below
#   .\deploy.ps1 -Target 1.2.3.4 another machine, same layout
#   .\deploy.ps1 -WhatIf         say what would move, touch nothing

param(
    [string]$Target = "100.116.52.73",
    [string]$User = "Server",
    [string]$RemoteRoot = "Animaculum",
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$dest = "\\$Target\Users\$User\$RemoteRoot"

# The project was called A_Nice_Bot until 2026-10-31, and the server may still
# have that folder name on disk.  Renaming it there is a deliberate act - a
# running process has the old path open - so fall back and say so instead of
# failing the deploy.
if (-not (Test-Path $dest) -and $RemoteRoot -eq "Animaculum") {
    $legacy = "\\$Target\Users\$User\A_Nice_Bot"
    if (Test-Path $legacy) {
        Write-Host "Server still has $legacy; using it (rename it when convenient)."
        $dest = $legacy
    }
}

if (-not (Test-Path $dest)) {
    throw "No such place: $dest - is the machine up, and is the share reachable?"
}

# Nothing here ships data\.  See the header.
$files = @("main.py", "uplink_config.py", "requirements.txt",
           "memory_report.py")
$dirs = @("core", "configs", "assets")

# /MIR would delete files the remote has and this PC does not - which is how
# a deploy script eats somebody's work.  /E copies and adds, never removes.
# /XF control.json keeps the operator's secret where it was made.
$roboArgs = @("/E", "/XD", "__pycache__", "/XF", "control.json",
              "/NFL", "/NDL", "/NJH", "/NJS", "/R:2", "/W:2")
if ($WhatIf) { $roboArgs += "/L" }

Write-Host "Shipping to $dest" -ForegroundColor Cyan
if ($WhatIf) { Write-Host "(what-if: nothing will be written)" -ForegroundColor Yellow }

foreach ($d in $dirs) {
    robocopy (Join-Path $here $d) (Join-Path $dest $d) @roboArgs | Out-Null
}

foreach ($f in $files) {
    Copy-Item (Join-Path $here $f) (Join-Path $dest $f) -Force -WhatIf:$WhatIf
}

if (-not $WhatIf) {
    Write-Host "Done.  Running process unchanged until it is restarted." -ForegroundColor Green
    Write-Host "data\ was not touched - the live memory stays where it is." -ForegroundColor Green
}
