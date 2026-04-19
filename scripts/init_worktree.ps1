param(
    [Parameter(Mandatory = $true)]
    [string]$Path,

    [string]$BranchName,

    [string]$BaseRef = "HEAD"
)

$ErrorActionPreference = "Stop"

function Fail([string]$Message) {
    Write-Error $Message
    exit 1
}

$repoRoot = git rev-parse --show-toplevel 2>$null
if (-not $repoRoot) {
    Fail "Current directory is not inside a git repository."
}

$targetPath = [System.IO.Path]::GetFullPath($Path)

if (-not $BranchName -or [string]::IsNullOrWhiteSpace($BranchName)) {
    $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $BranchName = "codex/worktree-$timestamp"
}

$existingBranch = git branch --list --format='%(refname:short)' $BranchName
if ($existingBranch) {
    Fail "Branch '$BranchName' already exists. Please provide a different -BranchName."
}

$existingWorktrees = git worktree list --porcelain
if ($existingWorktrees -match [regex]::Escape($targetPath.Replace('\', '/'))) {
    Fail "Target path '$targetPath' is already registered as a git worktree."
}

if (Test-Path -LiteralPath $targetPath) {
    $items = Get-ChildItem -LiteralPath $targetPath -Force
    if ($items.Count -gt 0) {
        Fail "Target path '$targetPath' already exists and is not empty."
    }
}

Write-Host "Repository: $repoRoot"
Write-Host "Base ref:    $BaseRef"
Write-Host "Branch:      $BranchName"
Write-Host "Target path: $targetPath"

git worktree add -b $BranchName $targetPath $BaseRef
if ($LASTEXITCODE -ne 0) {
    Fail "git worktree add failed."
}

Write-Host ""
Write-Host "Worktree initialized successfully."
Write-Host "Path:   $targetPath"
Write-Host "Branch: $BranchName"
