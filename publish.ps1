# Publish speech-to-text-agent to GitHub
# Run from PowerShell in this directory:
#   .\publish.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Checking git..."
if (-not (Test-Path .git)) {
    git init
    Write-Host "Initialized git repository."
}

Write-Host "Staging files..."
git add .gitignore LICENSE README.md requirements.txt transcribe.py server.py cli.py run.py static/

$status = git status --porcelain
if (-not $status) {
    Write-Host "Nothing to commit (already up to date)."
} else {
    git commit -m @"
Add local speech-to-text agent with web UI and CLI

Uses faster-whisper for offline transcription with a FastAPI web app
and command-line interface.
"@
    Write-Host "Committed."
}

Write-Host "Checking GitHub CLI..."
gh auth status
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "GitHub CLI is not authenticated. Run: gh auth login"
    exit 1
}

$repoName = "speech-to-text-agent"
Write-Host "Creating GitHub repo '$repoName'..."
gh repo create $repoName --public --source=. --remote=origin --push 2>&1
if ($LASTEXITCODE -ne 0) {
    $user = gh api user -q .login
    $fallback = "$user-speech-to-text-agent"
    Write-Host "Name may be taken. Trying '$fallback'..."
    gh repo create $fallback --public --source=. --remote=origin --push
}

if ($LASTEXITCODE -eq 0) {
    $url = gh repo view --json url -q .url
    Write-Host ""
    Write-Host "Published: $url"
} else {
    Write-Host ""
    Write-Host "Failed to create/push. You can push manually:"
    Write-Host "  git remote add origin https://github.com/YOUR_USERNAME/speech-to-text-agent.git"
    Write-Host "  git branch -M main"
    Write-Host "  git push -u origin main"
}
