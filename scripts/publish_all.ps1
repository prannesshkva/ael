# ==============================================================================
# 1-Click Local Publisher for `ael` (Apache-2.0 Open Source)
# Publishes to:
#   1. PyPI (`pip install ael`)
#   2. GitHub Container Registry (`ghcr.io/prannesshkva/ael:latest` & `:2.0.0`)
#   3. Red Hat Quay.io (`quay.io/prannessh_kva/ael:latest` & `:2.0.0`)
#   4. Official MCP Registry (`registry.modelcontextprotocol.io`)
#   5. CNCF Artifact Hub (`https://prannesshkva.github.io/ael`)
# ==============================================================================
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "[1/3] Running E2E Verification Suite..." -ForegroundColor Cyan
python tests/test_ael_engine_e2e.py

Write-Host "[2/3] Validating Official MCP Registry server.json..." -ForegroundColor Cyan
if (Test-Path ".\mcp-publisher.exe") { .\mcp-publisher.exe validate }

Write-Host "[3/3] Building PyPI Wheel & Source Distribution..." -ForegroundColor Cyan
Remove-Item -Recurse -Force dist, build -ErrorAction SilentlyContinue
python -m build
python -m twine check dist/*

Write-Host "`nReady-to-run Instant Publish Commands (All $0 Free):" -ForegroundColor Green
Write-Host "  • GitHub + GHCR : git push -u origin main --tags"
Write-Host "  • Red Hat Quay  : wsl bash -lc 'docker login quay.io && docker push quay.io/prannessh_kva/ael:2.0.0 && docker push quay.io/prannessh_kva/ael:latest'"
Write-Host "  • PyPI          : python -m twine upload dist/*"
Write-Host "  • MCP Registry  : .\mcp-publisher.exe login github ; .\mcp-publisher.exe publish"
Write-Host "  • Artifact Hub  : Add https://prannesshkva.github.io/ael on https://artifacthub.io"
