param(
    [string]$BranchPrefix = "codex/"
)

$ErrorActionPreference = "Stop"

function Get-WorktreeRecords {
    $records = @()
    $current = @{}

    foreach ($line in (git worktree list --porcelain)) {
        if ([string]::IsNullOrWhiteSpace($line)) {
            if ($current.Count -gt 0) {
                $records += [pscustomobject]$current
                $current = @{}
            }
            continue
        }

        $parts = $line -split ' ', 2
        $key = $parts[0]
        $value = if ($parts.Count -gt 1) { $parts[1] } else { $true }
        $current[$key] = $value
    }

    if ($current.Count -gt 0) {
        $records += [pscustomobject]$current
    }

    return $records
}

function Resolve-BranchName([string]$worktreePath) {
    $fullPath = [System.IO.Path]::GetFullPath($worktreePath)
    $leaf = Split-Path -Path $fullPath -Leaf
    $parentLeaf = Split-Path -Path (Split-Path -Path $fullPath -Parent) -Leaf

    $token = if ($leaf -and $leaf -ne "mypaper") { $leaf } else { $parentLeaf }
    if (-not $token) {
        $token = Get-Date -Format "yyyyMMdd-HHmmss"
    }

    return "$BranchPrefix$token"
}

$repoRoot = git rev-parse --show-toplevel 2>$null
if (-not $repoRoot) {
    throw "Current directory is not inside a git repository."
}

$records = Get-WorktreeRecords
if (-not $records) {
    Write-Host "No worktrees found."
    exit 0
}

foreach ($record in $records) {
    if (-not $record.PSObject.Properties.Name.Contains("detached")) {
        continue
    }

    $worktreePath = $record.worktree
    $headCommit = (git -C $worktreePath rev-parse HEAD).Trim()
    $branchName = Resolve-BranchName -worktreePath $worktreePath
    $candidate = $branchName
    $suffix = 1

    while ($true) {
        git show-ref --verify --quiet "refs/heads/$candidate"
        $exists = ($LASTEXITCODE -eq 0)
        if (-not $exists) {
            git branch $candidate $headCommit | Out-Null
            break
        }

        $existingCommit = (git rev-parse "refs/heads/$candidate").Trim()
        if ($existingCommit -eq $headCommit) {
            break
        }

        $candidate = "$branchName-$suffix"
        $suffix += 1
    }

    git -C $worktreePath symbolic-ref HEAD "refs/heads/$candidate" | Out-Null
    Write-Host "Attached $worktreePath -> $candidate"
}
