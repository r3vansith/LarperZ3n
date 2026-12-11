<#
.SYNOPSIS
    Setup-LarperZ3n — Modular installer, updater, and BYO-DLL scanner for LarperZ3n + optional PUNKSCALER.
.DESCRIPTION
    Downloads verified release binaries from GitHub Releases API (r3vansith/LarperZ3n and r3vansith/punkscaler),
    lets the user select F10 technologies and optional PUNKSCALER RDNA 4 plugin, scans local game libraries
    for user-owned proprietary DLLs (Bring Your Own DLLs — zero redistribution), and generates clean launchers.
#>
[CmdletBinding()]
param(
    [string]$InstallDir = '',
    [string]$GameDir = '',
    [ValidateSet('auto', 'x86-64-v3', 'znver3')]
    [string]$CpuArch = 'auto',
    [ValidateSet('1920x1080', '2560x1440')]
    [string]$PresetRes = '1920x1080',
    [string[]]$ExtraScanPaths = @(),
    [switch]$CheckOnly,
    [switch]$ScanOnly,
    [switch]$Update,
    [switch]$Unattended,
    [switch]$NoPunkScaler,
    [switch]$DevMode
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ManifestPath = Join-Path $ScriptDir 'manifest.json'
if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Missing manifest.json next to Setup-LarperZ3n.ps1 ($ManifestPath)"
}
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = (Get-Location).Path
}

#region Hardware Detection
function Get-HardwareProfile {
    $cpu = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1
    $gpus = @(Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -and $_.Name -notmatch 'Microsoft Basic|Virtual' })
    $cpuName = if ($cpu) { $cpu.Name.Trim() } else { 'Unknown CPU' }
    $cores = if ($cpu -and $cpu.NumberOfCores) { [int]$cpu.NumberOfCores } else { 4 }
    $threads = if ($cpu -and $cpu.NumberOfLogicalProcessors) { [int]$cpu.NumberOfLogicalProcessors } else { $cores }

    # Detect Zen 3/4/5 (Ryzen 5000/6000/7000/8000/9000, Threadripper 5000/7000, EPYC 7003/9004)
    $recommendedArch = 'x86-64-v3'
    if ($cpuName -match 'AMD\s+Ryzen.*?\b([56789]\d{3})\b' -or $cpuName -match 'EPYC\s+(7\d{2}3|9\d{3})') {
        $recommendedArch = 'znver3'
    }

    $primaryGpu = ($gpus | Sort-Object -Property AdapterRAM -Descending | Select-Object -First 1)
    $gpuName = if ($primaryGpu) { $primaryGpu.Name.Trim() } else { 'Unknown GPU' }
    $gpuTier = 'Other'
    if ($gpuName -match 'Radeon.*RX\s*9\d{3}|gfx120[01]') {
        $gpuTier = 'AMD-RDNA4'
    } elseif ($gpuName -match 'Radeon.*RX\s*7\d{3}|gfx110') {
        $gpuTier = 'AMD-RDNA3'
    } elseif ($gpuName -match 'AMD|Radeon') {
        $gpuTier = 'AMD-Other'
    } elseif ($gpuName -match 'NVIDIA|GeForce|RTX') {
        $gpuTier = 'NVIDIA'
    } elseif ($gpuName -match 'Intel|Arc') {
        $gpuTier = 'Intel'
    }

    [PSCustomObject]@{
        CpuName         = $cpuName
        PhysicalCores   = $cores
        LogicalThreads  = $threads
        RecommendedArch = $recommendedArch
        GpuName         = $gpuName
        GpuTier         = $gpuTier
    }
}
#endregion

#region Validation & Hashing Helpers
function Test-PeBinary {
    param([string]$FilePath, [long]$MinSizeBytes = 1024)
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) { return $false }
    $fi = Get-Item -LiteralPath $FilePath
    if ($fi.Length -lt $MinSizeBytes) { return $false }
    try {
        $fs = [System.IO.File]::OpenRead($FilePath)
        try {
            $buf = New-Object byte[] 2
            $read = $fs.Read($buf, 0, 2)
            return ($read -eq 2 -and $buf[0] -eq 0x4D -and $buf[1] -eq 0x5A) # 'MZ'
        } finally {
            $fs.Dispose()
        }
    } catch {
        return $false
    }
}

function Get-FileSha256 {
    param([string]$FilePath)
    return (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-VersionTuple {
    param([string]$FilePath)
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($FilePath)
        if ($vi -and $vi.FileVersion) {
            return [PSCustomObject]@{
                Text  = $vi.FileVersion.Trim()
                Major = $vi.FileMajorPart
                Minor = $vi.FileMinorPart
                Build = $vi.FileBuildPart
                Priv  = $vi.FilePrivatePart
            }
        }
    } catch {}
    return [PSCustomObject]@{ Text = 'unknown'; Major = 0; Minor = 0; Build = 0; Priv = 0 }
}

function Parse-Sha256Sums {
    param([string]$Text)
    $map = @{}
    foreach ($line in ($Text -split "`r?`n")) {
        $t = $line.Trim()
        if ($t -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $hash = $Matches[1].ToLowerInvariant()
            $name = [System.IO.Path]::GetFileName($Matches[2].Trim())
            $map[$name.ToLowerInvariant()] = $hash
        }
    }
    return $map
}
#endregion

#region GitHub Releases API
function Get-LatestGitHubRelease {
    param([string]$ApiUrl)
    $headers = @{
        'User-Agent' = 'Setup-LarperZ3n/1.0'
        'Accept'     = 'application/vnd.github+json'
    }
    try {
        $rel = Invoke-RestMethod -Uri $ApiUrl -Headers $headers -TimeoutSec 20
        return [PSCustomObject]@{
            Available   = $true
            TagName     = $rel.tag_name
            Name        = $rel.name
            PublishedAt = $rel.published_at
            HtmlUrl     = $rel.html_url
            Assets      = @($rel.assets)
            Error       = $null
        }
    } catch {
        return [PSCustomObject]@{
            Available   = $false
            TagName     = $null
            Name        = $null
            PublishedAt = $null
            HtmlUrl     = $null
            Assets      = @()
            Error       = $_.Exception.Message
        }
    }
}

function Invoke-VerifiedReleaseDownload {
    param(
        [Parameter(Mandatory)]$Release,
        [Parameter(Mandatory)][string]$AssetName,
        [Parameter(Mandatory)][string]$DestinationPath,
        [hashtable]$ChecksumMap,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $asset = $Release.Assets | Where-Object { $_.name -ieq $AssetName } | Select-Object -First 1
    if (-not $asset) {
        throw "Asset '$AssetName' not found in release $($Release.TagName)."
    }
    $tmpPath = "$DestinationPath.download"
    $parent = Split-Path -Parent $DestinationPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    & $Log "Downloading $AssetName ($($Release.TagName))..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpPath -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.0' } -TimeoutSec 120

    $actualHash = Get-FileSha256 -FilePath $tmpPath
    $key = $AssetName.ToLowerInvariant()
    if ($ChecksumMap -and $ChecksumMap.ContainsKey($key)) {
        $expected = $ChecksumMap[$key]
        if ($actualHash -ne $expected) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for ${AssetName}: expected $expected, got $actualHash"
        }
        & $Log "SHA-256 verified OK: $AssetName ($($actualHash.Substring(0, 12))...)"
    } else {
        & $Log "Warning: no SHA256SUMS entry for $AssetName (hash: $($actualHash.Substring(0, 12))...)"
    }
    Move-Item -LiteralPath $tmpPath -Destination $DestinationPath -Force
    return $actualHash
}
#endregion

#region BYO-DLL Scanner
function Get-SteamLibraryRoots {
    $roots = [System.Collections.Generic.List[string]]::new()
    $steamPaths = @()
    try {
        $reg = Get-ItemProperty -Path 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue
        if ($reg -and $reg.SteamPath) { $steamPaths += $reg.SteamPath.Replace('/', '\') }
    } catch {}
    $steamPaths += 'C:\Program Files (x86)\Steam'
    $steamPaths += 'C:\Program Files\Steam'

    foreach ($sp in ($steamPaths | Select-Object -Unique)) {
        $vdf = Join-Path $sp 'steamapps\libraryfolders.vdf'
        if (Test-Path -LiteralPath $vdf) {
            try {
                $content = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8
                $matches = [regex]::Matches($content, '"path"\s+"([^"]+)"')
                foreach ($m in $matches) {
                    $lib = $m.Groups[1].Value.Replace('\\', '\')
                    $common = Join-Path $lib 'steamapps\common'
                    if (Test-Path -LiteralPath $common) { $roots.Add($common) }
                }
            } catch {}
        }
    }
    return $roots
}

function Get-ScanRoots {
    param([string[]]$ExtraPaths = @())
    $set = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($r in (Get-SteamLibraryRoots)) {
        if (Test-Path -LiteralPath $r) { [void]$set.Add($r) }
    }
    foreach ($r in $Manifest.scanRoots) {
        if (Test-Path -LiteralPath $r) { [void]$set.Add($r) }
    }
    foreach ($r in $ExtraPaths) {
        if ($r -and (Test-Path -LiteralPath $r)) { [void]$set.Add($r) }
    }
    return @($set)
}

function Get-RequiredByoDlls {
    param([string[]]$SelectedModules)
    $needed = @()
    foreach ($dll in $Manifest.byoDlls) {
        $match = $false
        foreach ($mod in $dll.requiredBy) {
            if ($SelectedModules -contains $mod) { $match = $true; break }
        }
        if ($match) { $needed += $dll }
    }
    return $needed
}

function Find-LocalByoDlls {
    param(
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [Parameter(Mandatory)][string[]]$SelectedModules,
        [string[]]$ExtraPaths = @(),
        [int]$MaxDepth = 5,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $required = Get-RequiredByoDlls -SelectedModules $SelectedModules
    $results = @{}
    $wantedNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

    foreach ($dll in $required) {
        $destFull = Join-Path $TargetInstallDir $dll.targetRelPath
        $installed = Test-PeBinary -FilePath $destFull -MinSizeBytes ([long]$dll.minSizeBytes)
        $results[$dll.fileName.ToLowerInvariant()] = [PSCustomObject]@{
            FileName       = $dll.fileName
            TargetRelPath  = $dll.targetRelPath
            TargetFullPath = $destFull
            Vendor         = $dll.vendor
            Optional       = [bool]$dll.optional
            MinSizeBytes   = [long]$dll.minSizeBytes
            Status         = if ($installed) { 'Installed' } else { 'Missing' }
            InstalledVer   = if ($installed) { (Get-VersionTuple $destFull).Text } else { '' }
            BestCandidate  = $null
            Candidates     = [System.Collections.Generic.List[object]]::new()
        }
        if (-not $installed) {
            [void]$wantedNames.Add($dll.fileName)
        }
    }

    if ($wantedNames.Count -eq 0) {
        & $Log "All required BYO-DLLs are already present in $TargetInstallDir."
        return $results.Values
    }

    $roots = Get-ScanRoots -ExtraPaths $ExtraPaths
    & $Log ("Scanning $($roots.Count) local game library root(s) for $($wantedNames.Count) missing DLL(s)...")

    $installNorm = [System.IO.Path]::GetFullPath($TargetInstallDir).TrimEnd('\')
    foreach ($root in $roots) {
        $queue = [System.Collections.Generic.Queue[object]]::new()
        $queue.Enqueue([PSCustomObject]@{ Path = $root; Depth = 0 })

        while ($queue.Count -gt 0) {
            $curr = $queue.Dequeue()
            if ($curr.Path.StartsWith($installNorm, [System.StringComparison]::OrdinalIgnoreCase)) { continue }
            try {
                foreach ($f in [System.IO.Directory]::EnumerateFiles($curr.Path, '*.dll')) {
                    $fn = [System.IO.Path]::GetFileName($f)
                    if ($wantedNames.Contains($fn)) {
                        $entry = $results[$fn.ToLowerInvariant()]
                        if (Test-PeBinary -FilePath $f -MinSizeBytes $entry.MinSizeBytes) {
                            $ver = Get-VersionTuple -FilePath $f
                            $fi = Get-Item -LiteralPath $f
                            $entry.Candidates.Add([PSCustomObject]@{
                                Path    = $f
                                Size    = $fi.Length
                                Version = $ver.Text
                                SortKey = ('{0:D5}.{1:D5}.{2:D5}.{3:D5}.{4:D12}' -f $ver.Major, $ver.Minor, $ver.Build, $ver.Priv, $fi.Length)
                            })
                        }
                    }
                }
                if ($curr.Depth -lt $MaxDepth) {
                    foreach ($sub in [System.IO.Directory]::EnumerateDirectories($curr.Path)) {
                        $leaf = [System.IO.Path]::GetFileName($sub)
                        if ($leaf -match '^(\.git|node_modules|__pycache__|shadercache|crashdumps)$') { continue }
                        $queue.Enqueue([PSCustomObject]@{ Path = $sub; Depth = ($curr.Depth + 1) })
                    }
                }
            } catch {}
        }
    }

    foreach ($entry in $results.Values) {
        if ($entry.Status -eq 'Missing' -and $entry.Candidates.Count -gt 0) {
            $best = $entry.Candidates | Sort-Object -Property SortKey -Descending | Select-Object -First 1
            $entry.BestCandidate = $best
            $entry.Status = 'FoundLocal'
        }
    }
    return $results.Values
}

function Import-ByoDllFile {
    param(
        [Parameter(Mandatory)][string]$SourcePath,
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $fn = [System.IO.Path]::GetFileName($SourcePath)
    $spec = $Manifest.byoDlls | Where-Object { $_.fileName -ieq $fn } | Select-Object -First 1
    if (-not $spec) {
        throw "Unrecognized DLL '$fn'. Expected one of: $((($Manifest.byoDlls | ForEach-Object { $_.fileName }) -join ', '))"
    }
    if (-not (Test-PeBinary -FilePath $SourcePath -MinSizeBytes ([long]$spec.minSizeBytes))) {
        throw "'$fn' failed PE header (MZ) or minimum size validation (>= $([math]::Round($spec.minSizeBytes / 1KB)) KB)."
    }
    $destFull = Join-Path $TargetInstallDir $spec.targetRelPath
    $parent = Split-Path -Parent $destFull
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    Copy-Item -LiteralPath $SourcePath -Destination $destFull -Force
    $hash = Get-FileSha256 -FilePath $destFull
    $ver = (Get-VersionTuple -FilePath $destFull).Text
    & $Log "Imported $fn -> $($spec.targetRelPath) (v$ver, SHA-256: $($hash.Substring(0, 12))...)"
    return [PSCustomObject]@{ FileName = $fn; Target = $spec.targetRelPath; Version = $ver; Sha256 = $hash }
}
#endregion

#region Presets & Launchers
function Write-SafeOptiScalerPreset {
    param(
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [bool]$EnableDlssgXeFg = $true,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $binDir = Join-Path $TargetInstallDir 'bin'
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    $iniPath = Join-Path $binDir 'OptiScaler.ini'
    if (Test-Path -LiteralPath $iniPath) {
        $bak = "$iniPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $iniPath -Destination $bak -Force
        & $Log "Backed up existing OptiScaler.ini -> $(Split-Path -Leaf $bak)"
    }
    $fgBlock = if ($EnableDlssgXeFg) {
@"
[FrameGen]
Enabled = true
FGInput = Upscaler
FGOutput = FlipMeter
FGNvngxReplacement = DLSSG-XeFG

[FlipMeter]
InterpolationCount = 3
"@
    } else {
@"
[FrameGen]
Enabled = false
FGInput = auto
FGOutput = auto
FGNvngxReplacement = auto
"@
    }

    $content = @"
; Generated by Setup-LarperZ3n (AMD RDNA 4 safe baseline)
; Strictly decoupled external PUNKSCALER config — never modifies LarperZ3n F10 / settings.ini.

[Spoofing]
Dxgi = false

[Upscalers]
Dx11Upscaler = auto
Dx12Upscaler = ffx
VulkanUpscaler = auto

[OpenRR]
RrBackend = openrr
Fp8 = true
NrBackend = off
AmdGraphicsWait = 0

[Mochizuki]
MochizukiRenoIntensity = auto
MochizukiRenoLocalTone = auto

$fgBlock

[DLSSG]
UseGamesReflexMarkers = auto
OverrideInterpolationCount = auto
OverrideForceDMFG = auto
ForceDMFG = auto

[fakenvapi]
EnableTraceLogging = auto
ForceLatencyFlex = auto
ForceReflex = auto
"@
    [System.IO.File]::WriteAllText($iniPath, $content, [System.Text.UTF8Encoding]::new($false))
    & $Log "Wrote RDNA 4 safe preset: bin\OptiScaler.ini (Dxgi=false, OpenRR FP8)"
}

function Write-SafeSettingsPreset {
    param(
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [string]$Resolution = '1920x1080',
        [bool]$UseOpenRR = $true,
        [switch]$ForceOverwrite,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $settingsDir = Join-Path $TargetInstallDir 'data\7952987A'
    New-Item -ItemType Directory -Force -Path $settingsDir | Out-Null
    $settingsPath = Join-Path $settingsDir 'settings.ini'
    if ((Test-Path -LiteralPath $settingsPath) -and -not $ForceOverwrite) {
        & $Log "Preserved existing data\7952987A\settings.ini (never overwritten on update)."
        return
    }
    if (Test-Path -LiteralPath $settingsPath) {
        $bak = "$settingsPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $settingsPath -Destination $bak -Force
        & $Log "Backed up existing settings.ini -> $(Split-Path -Leaf $bak)"
    }
    $upscaler = if ($UseOpenRR) { 'dlss-rr' } else { 'fsr' }
    $content = @"
; LarperZ3n AMD RDNA 4 validated preset (generated by Setup-LarperZ3n)
[picture]
resolution = $Resolution
frame_rate = default
upscaler = $upscaler
upscaler_mode = ultra quality
upscaler_sharpening = off
frame_generation = off
frame_generator = default
reflex = off
antilag2 = off
sync_interval = 0
borderless = on
nvapi_cvv = off

[untested]
desired_fps = 30
global_illumination_quality = high
local_shadow_quality = ultra
mirror_quality = high
reflection_quality = ultra
texture_quality = high
bvh_quality = low
rt_directional_shadows = low
rt_local_shadows = low
rt_dynamic_shadows = off
shadow_long_shadows = off
shadow_particle_shadows = off
shadow_soft_shadows = high
lod_scale = 0.75
grass_lod = 0.5
small_cull_threshold = 2
"@
    [System.IO.File]::WriteAllText($settingsPath, $content, [System.Text.UTF8Encoding]::new($false))
    & $Log "Wrote RDNA 4 preset: data\7952987A\settings.ini ($Resolution, upscaler=$upscaler)"
}

function Write-CleanLaunchers {
    param(
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $binDir = Join-Path $TargetInstallDir 'bin'
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null

    $launcherPs1 = @'
param(
    [switch]$Intro,
    [switch]$SeriesS,
    [switch]$NoPunkScaler,
    [string]$Res = '1920x1080'
)
$ErrorActionPreference = 'Stop'
$bin  = $PSScriptRoot
$here = Split-Path -Parent $bin

$gameFile = Join-Path $here 'game-dir.txt'
if (-not (Test-Path -LiteralPath $gameFile)) { throw "Missing game-dir.txt in $here. Run Setup-LarperZ3n first." }
$gameDir = (Get-Content -LiteralPath $gameFile -Encoding UTF8 -TotalCount 1).Trim()
$title   = Join-Path $gameDir 'game_scarlett_master.exe'
if (-not (Test-Path -LiteralPath $title)) { throw "Game executable not found: $title" }

$winmmActive   = Join-Path $bin 'winmm.dll'
$winmmDisabled = Join-Path $bin 'winmm.dll.disabled'
$pausedPunk    = $false
if (-not $NoPunkScaler -and -not (Test-Path -LiteralPath $winmmActive) -and (Test-Path -LiteralPath $winmmDisabled)) {
    Move-Item -LiteralPath $winmmDisabled -Destination $winmmActive -Force
}

Get-ChildItem env:LARP_* -ErrorAction SilentlyContinue | ForEach-Object { Remove-Item "env:$($_.Name)" }

$cores = (Get-CimInstance Win32_Processor | Select-Object -First 1).NumberOfCores
if (-not $cores -or $cores -lt 4) { $cores = 4 }
$subWorkers = [Math]::Max(3, [Math]::Min(8, $cores - 1))

$env:LARP_CACHE_DIR        = Join-Path $here 'cache'
$env:LARP_DATA_DIR         = Join-Path $here 'data'
$env:LARP_FSR_PATH         = Join-Path $bin  'fsr'
$env:LARP_DLSS_PATH        = Join-Path $bin  'dlss'
$env:LARP_XESS_PATH        = Join-Path $bin  'xess'
$env:LARP_RESOLUTION       = $Res
$env:LARP_DISPLAY_MODE     = 'borderless'
$env:LARP_SKIP_INTRO       = '1'
$env:LARP_SUBRENDER_WORKERS = [string]$subWorkers
$env:LARP_DSTORAGE_WORKERS = '4'
$env:LARP_FG_HUDLESS       = '1'
$env:LARP_KILLS_GO_ON      = 'all'
$env:LARP_NO_ADVISOR       = '1'
$env:LARP_LOG              = 'info'

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force -Path $env:LARP_CACHE_DIR, $env:LARP_DATA_DIR, $logs | Out-Null
$log = Join-Path $logs ("play-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')

$exe = Join-Path $bin 'larperzen.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "Missing $exe. Run Setup-LarperZ3n to download release binaries." }

$args_ = @('run', "`"$title`"", '--execute')
if ($SeriesS) { $args_ += @('--console', 'series-s') }
$args_ += '--'
if (-not $Intro) { $args_ += '-skipToIIS' }

$exitCode = 1
try {
    if ($NoPunkScaler -and (Test-Path -LiteralPath $winmmActive)) {
        Move-Item -LiteralPath $winmmActive -Destination $winmmDisabled -Force
        $pausedPunk = $true
    }
    Set-Location $here
    $p = Start-Process -FilePath $exe -ArgumentList $args_ -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $p.Handle
    try { $p.PriorityClass = 'High' } catch {}
    $p.WaitForExit()
    $exitCode = $p.ExitCode
} finally {
    if ($pausedPunk -and (Test-Path -LiteralPath $winmmDisabled)) {
        Move-Item -LiteralPath $winmmDisabled -Destination $winmmActive -Force
    }
}
if (Test-Path -LiteralPath "$log.err") {
    Get-Content -LiteralPath "$log.err" | Add-Content -LiteralPath $log
    Remove-Item -LiteralPath "$log.err" -Force
}
Copy-Item -LiteralPath $log -Destination (Join-Path $logs 'play.log') -Force
exit $exitCode
'@
    [System.IO.File]::WriteAllText((Join-Path $binDir 'launch-larperzen.ps1'), $launcherPs1, [System.Text.UTF8Encoding]::new($false))

    $cmd1080 = "@echo off`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0bin\launch-larperzen.ps1`" -Res 1920x1080 %*`r`n"
    $cmd1440 = "@echo off`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0bin\launch-larperzen.ps1`" -Res 2560x1440 %*`r`n"
    [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'Play-LarperZ3n-1080p.cmd'), $cmd1080, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'Play-LarperZ3n-1440p.cmd'), $cmd1440, [System.Text.UTF8Encoding]::new($false))
    & $Log "Generated clean launchers: Play-LarperZ3n-1080p.cmd, Play-LarperZ3n-1440p.cmd"
}
#endregion

#region Core Install / Update Pipeline
function Invoke-InstallOrUpdate {
    param(
        [Parameter(Mandatory)][string]$TargetInstallDir,
        [string]$TargetGameDir,
        [string]$ArchChoice,
        [string]$Resolution,
        [string[]]$SelectedModules,
        [bool]$IsUpdateOnly = $false,
        [bool]$AutoCopyFoundDlls = $true,
        [string[]]$ExtraPaths = @(),
        [scriptblock]$Log = { param($m) Write-Host $m }
    )
    $hw = Get-HardwareProfile
    $arch = if ($ArchChoice -eq 'auto') { $hw.RecommendedArch } else { $ArchChoice }
    $binDir = Join-Path $TargetInstallDir 'bin'
    New-Item -ItemType Directory -Force -Path $TargetInstallDir, $binDir | Out-Null

    if (-not [string]::IsNullOrWhiteSpace($TargetGameDir)) {
        $exeCheck = Join-Path $TargetGameDir 'game_scarlett_master.exe'
        if (-not (Test-Path -LiteralPath $exeCheck)) {
            & $Log "Warning: game_scarlett_master.exe not found inside '$TargetGameDir'."
        }
        [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'game-dir.txt'), $TargetGameDir.Trim(), [System.Text.UTF8Encoding]::new($false))
        & $Log "Saved game-dir.txt -> $TargetGameDir"
    }

    $verFile = Join-Path $TargetInstallDir '.larperzen-version.json'
    $localVer = if (Test-Path -LiteralPath $verFile) {
        Get-Content -LiteralPath $verFile -Raw -Encoding UTF8 | ConvertFrom-Json
    } else {
        [PSCustomObject]@{ larperzen = ''; punkscaler = ''; arch = $arch }
    }

    # 1. Core LarperZ3n release
    $lzRel = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.larperzen.releasesLatestApi
    if ($lzRel.Available) {
        if ($IsUpdateOnly -and $localVer.larperzen -eq $lzRel.TagName) {
            & $Log "LarperZ3n is already up to date ($($lzRel.TagName))."
        } else {
            $sums = @{}
            $sumAsset = $lzRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.larperzen.checksumAsset } | Select-Object -First 1
            if ($sumAsset) {
                $sumText = (Invoke-WebRequest -Uri $sumAsset.browser_download_url -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.0' } -TimeoutSec 30).Content
                $sums = Parse-Sha256Sums -Text $sumText
            }
            $exeAssetName = $Manifest.repos.larperzen.assets.$arch
            Invoke-VerifiedReleaseDownload -Release $lzRel -AssetName $exeAssetName -DestinationPath (Join-Path $binDir 'larperzen.exe') -ChecksumMap $sums -Log $Log | Out-Null
            if ($lzRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.larperzen.assets.sdl3 }) {
                Invoke-VerifiedReleaseDownload -Release $lzRel -AssetName $Manifest.repos.larperzen.assets.sdl3 -DestinationPath (Join-Path $binDir 'SDL3.dll') -ChecksumMap $sums -Log $Log | Out-Null
            }
            $localVer.larperzen = $lzRel.TagName
            $localVer.arch = $arch
        }
    } else {
        & $Log "LarperZ3n GitHub Release not published yet or offline ($($lzRel.Error)). Skipping binary download."
    }

    # 2. Optional PUNKSCALER release
    if ($SelectedModules -contains 'punkscaler') {
        $pkRel = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.punkscaler.releasesLatestApi
        if ($pkRel.Available) {
            if ($IsUpdateOnly -and $localVer.punkscaler -eq $pkRel.TagName) {
                & $Log "PUNKSCALER is already up to date ($($pkRel.TagName))."
            } else {
                $pkSums = @{}
                $pkSumAsset = $pkRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.punkscaler.checksumAsset } | Select-Object -First 1
                if ($pkSumAsset) {
                    $pkSumText = (Invoke-WebRequest -Uri $pkSumAsset.browser_download_url -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.0' } -TimeoutSec 30).Content
                    $pkSums = Parse-Sha256Sums -Text $pkSumText
                }
                Invoke-VerifiedReleaseDownload -Release $pkRel -AssetName $Manifest.repos.punkscaler.assets.proxy -DestinationPath (Join-Path $binDir 'winmm.dll') -ChecksumMap $pkSums -Log $Log | Out-Null
                $localVer.punkscaler = $pkRel.TagName
            }
        } else {
            & $Log "PUNKSCALER GitHub Release not published yet or offline ($($pkRel.Error)). Skipping winmm.dll download."
        }
        if (-not $IsUpdateOnly) {
            Write-SafeOptiScalerPreset -TargetInstallDir $TargetInstallDir -EnableDlssgXeFg ($SelectedModules -contains 'dlssg_xefg') -Log $Log
        }
    }

    # 3. Presets & Launchers (never overwrite settings.ini on update)
    if ($SelectedModules -contains 'preset_rdna4') {
        Write-SafeSettingsPreset -TargetInstallDir $TargetInstallDir -Resolution $Resolution -UseOpenRR ($SelectedModules -contains 'openrr_fp8') -ForceOverwrite:(-not $IsUpdateOnly) -Log $Log
    }
    if (-not $IsUpdateOnly) {
        Write-CleanLaunchers -TargetInstallDir $TargetInstallDir -Log $Log
    }

    # 4. BYO-DLL local scan & copy
    $scanResults = Find-LocalByoDlls -TargetInstallDir $TargetInstallDir -SelectedModules $SelectedModules -ExtraPaths $ExtraPaths -Log $Log
    foreach ($item in $scanResults) {
        if ($item.Status -eq 'FoundLocal' -and $AutoCopyFoundDlls -and $item.BestCandidate) {
            Import-ByoDllFile -SourcePath $item.BestCandidate.Path -TargetInstallDir $TargetInstallDir -Log $Log | Out-Null
            $item.Status = 'Installed'
        }
    }

    $localVer | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $verFile -Encoding UTF8
    return $scanResults
}
#endregion

#region WinForms GUI (Matte Tonal Graphite)
function Show-SetupGui {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    [System.Windows.Forms.Application]::EnableVisualStyles()

    $hw = Get-HardwareProfile

    $bgWindow = [System.Drawing.Color]::FromArgb(21, 21, 21)
    $bgCard   = [System.Drawing.Color]::FromArgb(28, 28, 28)
    $bgCtrl   = [System.Drawing.Color]::FromArgb(34, 34, 34)
    $bgBtn    = [System.Drawing.Color]::FromArgb(48, 48, 48)
    $fgMain   = [System.Drawing.Color]::FromArgb(232, 232, 232)
    $fgMuted  = [System.Drawing.Color]::FromArgb(164, 164, 164)
    $fontUi   = New-Object System.Drawing.Font('Segoe UI', 9.5)
    $fontBold = New-Object System.Drawing.Font('Segoe UI', 9.5, [System.Drawing.FontStyle]::Bold)
    $fontMono = New-Object System.Drawing.Font('Consolas', 8.5)

    $form = New-Object System.Windows.Forms.Form
    $form.Text = 'Setup-LarperZ3n — Modular Installer & BYO-DLL Scanner'
    $form.Size = New-Object System.Drawing.Size(820, 720)
    $form.StartPosition = 'CenterScreen'
    $form.BackColor = $bgWindow
    $form.ForeColor = $fgMain
    $form.Font = $fontUi
    $form.FormBorderStyle = 'FixedDialog'
    $form.MaximizeBox = $false

    # Hardware banner
    $lblHw = New-Object System.Windows.Forms.Label
    $lblHw.Text = "CPU: $($hw.CpuName) ($($hw.PhysicalCores)c/$($hw.LogicalThreads)t -> $($hw.RecommendedArch))   |   GPU: $($hw.GpuName) [$($hw.GpuTier)]"
    $lblHw.Location = New-Object System.Drawing.Point(16, 12)
    $lblHw.Size = New-Object System.Drawing.Size(772, 24)
    $lblHw.ForeColor = $fgMuted
    $form.Controls.Add($lblHw)

    # Paths panel
    $lblInst = New-Object System.Windows.Forms.Label
    $lblInst.Text = 'Install Folder:'
    $lblInst.Location = New-Object System.Drawing.Point(16, 44)
    $lblInst.Size = New-Object System.Drawing.Size(105, 22)
    $form.Controls.Add($lblInst)

    $txtInst = New-Object System.Windows.Forms.TextBox
    $txtInst.Text = $InstallDir
    $txtInst.Location = New-Object System.Drawing.Point(125, 42)
    $txtInst.Size = New-Object System.Drawing.Size(570, 24)
    $txtInst.BackColor = $bgCtrl; $txtInst.ForeColor = $fgMain; $txtInst.BorderStyle = 'FixedSingle'
    $form.Controls.Add($txtInst)

    $btnInst = New-Object System.Windows.Forms.Button
    $btnInst.Text = 'Browse...'
    $btnInst.Location = New-Object System.Drawing.Point(703, 41)
    $btnInst.Size = New-Object System.Drawing.Size(85, 26)
    $btnInst.BackColor = $bgBtn; $btnInst.ForeColor = $fgMain; $btnInst.FlatStyle = 'Flat'
    $btnInst.Add_Click({
        $fbd = New-Object System.Windows.Forms.FolderBrowserDialog
        $fbd.SelectedPath = $txtInst.Text
        if ($fbd.ShowDialog() -eq 'OK') { $txtInst.Text = $fbd.SelectedPath }
    })
    $form.Controls.Add($btnInst)

    $lblGame = New-Object System.Windows.Forms.Label
    $lblGame.Text = 'Game Folder:'
    $lblGame.Location = New-Object System.Drawing.Point(16, 76)
    $lblGame.Size = New-Object System.Drawing.Size(105, 22)
    $form.Controls.Add($lblGame)

    $txtGame = New-Object System.Windows.Forms.TextBox
    $txtGame.Text = $GameDir
    $txtGame.Location = New-Object System.Drawing.Point(125, 74)
    $txtGame.Size = New-Object System.Drawing.Size(570, 24)
    $txtGame.BackColor = $bgCtrl; $txtGame.ForeColor = $fgMain; $txtGame.BorderStyle = 'FixedSingle'
    $form.Controls.Add($txtGame)

    $btnGame = New-Object System.Windows.Forms.Button
    $btnGame.Text = 'Browse...'
    $btnGame.Location = New-Object System.Drawing.Point(703, 73)
    $btnGame.Size = New-Object System.Drawing.Size(85, 26)
    $btnGame.BackColor = $bgBtn; $btnGame.ForeColor = $fgMain; $btnGame.FlatStyle = 'Flat'
    $btnGame.Add_Click({
        $fbd = New-Object System.Windows.Forms.FolderBrowserDialog
        if ($txtGame.Text) { $fbd.SelectedPath = $txtGame.Text }
        if ($fbd.ShowDialog() -eq 'OK') { $txtGame.Text = $fbd.SelectedPath }
    })
    $form.Controls.Add($btnGame)

    # Modules panel
    $grpMods = New-Object System.Windows.Forms.GroupBox
    $grpMods.Text = 'Modules & F10 Technologies'
    $grpMods.Location = New-Object System.Drawing.Point(16, 112)
    $grpMods.Size = New-Object System.Drawing.Size(772, 190)
    $grpMods.BackColor = $bgCard; $grpMods.ForeColor = $fgMain
    $form.Controls.Add($grpMods)

    $checkBoxes = @{}
    $y = 24
    foreach ($mod in $Manifest.modules) {
        $cb = New-Object System.Windows.Forms.CheckBox
        $cb.Text = $mod.label
        $cb.Checked = [bool]$mod.defaultEnabled
        $cb.Location = New-Object System.Drawing.Point(14, $y)
        $cb.Size = New-Object System.Drawing.Size(740, 24)
        $cb.ForeColor = $fgMain
        $grpMods.Controls.Add($cb)
        $checkBoxes[$mod.id] = $cb
        $y += 26
    }

    # BYO-DLL panel with Drag & Drop
    $grpDll = New-Object System.Windows.Forms.GroupBox
    $grpDll.Text = 'BYO-DLL Status (Bring Your Own DLLs — Drop proprietary DLLs here to validate & import)'
    $grpDll.Location = New-Object System.Drawing.Point(16, 312)
    $grpDll.Size = New-Object System.Drawing.Size(772, 185)
    $grpDll.BackColor = $bgCard; $grpDll.ForeColor = $fgMain
    $grpDll.AllowDrop = $true
    $form.Controls.Add($grpDll)

    $lv = New-Object System.Windows.Forms.ListView
    $lv.Location = New-Object System.Drawing.Point(12, 22)
    $lv.Size = New-Object System.Drawing.Size(748, 150)
    $lv.View = 'Details'
    $lv.FullRowSelect = $true
    $lv.BackColor = $bgCtrl; $lv.ForeColor = $fgMain
    $lv.AllowDrop = $true
    [void]$lv.Columns.Add('DLL', 235)
    [void]$lv.Columns.Add('Status', 95)
    [void]$lv.Columns.Add('Target Path', 220)
    [void]$lv.Columns.Add('Version / Source', 190)
    $grpDll.Controls.Add($lv)

    # Log box
    $txtLog = New-Object System.Windows.Forms.TextBox
    $txtLog.Multiline = $true
    $txtLog.ReadOnly = $true
    $txtLog.ScrollBars = 'Vertical'
    $txtLog.Location = New-Object System.Drawing.Point(16, 508)
    $txtLog.Size = New-Object System.Drawing.Size(772, 120)
    $txtLog.BackColor = $bgCtrl; $txtLog.ForeColor = $fgMuted; $txtLog.Font = $fontMono; $txtLog.BorderStyle = 'FixedSingle'
    $form.Controls.Add($txtLog)

    $appendLog = {
        param([string]$msg)
        $txtLog.AppendText("[$(Get-Date -Format 'HH:mm:ss')] $msg`r`n")
        [System.Windows.Forms.Application]::DoEvents()
    }

    $getSelectedMods = {
        $list = @()
        foreach ($k in $checkBoxes.Keys) {
            if ($checkBoxes[$k].Checked) { $list += $k }
        }
        return $list
    }

    $refreshDllList = {
        param($items)
        $lv.Items.Clear()
        foreach ($it in $items) {
            $row = New-Object System.Windows.Forms.ListViewItem($it.FileName)
            [void]$row.SubItems.Add($it.Status)
            [void]$row.SubItems.Add($it.TargetRelPath)
            $detail = if ($it.Status -eq 'Installed') { "v$($it.InstalledVer)" } elseif ($it.BestCandidate) { "v$($it.BestCandidate.Version) ($($it.BestCandidate.Path))" } else { 'Place manually or drag & drop' }
            [void]$row.SubItems.Add($detail)
            [void]$lv.Items.Add($row)
        }
    }

    $onDrop = {
        param($sender, $e)
        if ($e.Data.GetDataPresent([Windows.Forms.DataFormats]::FileDrop)) {
            $files = $e.Data.GetData([Windows.Forms.DataFormats]::FileDrop)
            foreach ($f in $files) {
                try {
                    Import-ByoDllFile -SourcePath $f -TargetInstallDir $txtInst.Text -Log $appendLog | Out-Null
                } catch {
                    & $appendLog "Import error: $($_.Exception.Message)"
                }
            }
            $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
            & $refreshDllList $res
        }
    }
    $onDragEnter = { param($s, $e) if ($e.Data.GetDataPresent([Windows.Forms.DataFormats]::FileDrop)) { $e.Effect = 'Copy' } }
    $grpDll.Add_DragEnter($onDragEnter); $grpDll.Add_DragDrop($onDrop)
    $lv.Add_DragEnter($onDragEnter); $lv.Add_DragDrop($onDrop)

    # Action buttons
    $btnScan = New-Object System.Windows.Forms.Button
    $btnScan.Text = 'Scan Local DLLs'
    $btnScan.Location = New-Object System.Drawing.Point(16, 640)
    $btnScan.Size = New-Object System.Drawing.Size(150, 32)
    $btnScan.BackColor = $bgBtn; $btnScan.ForeColor = $fgMain; $btnScan.FlatStyle = 'Flat'
    $btnScan.Add_Click({
        $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
        & $refreshDllList $res
    })
    $form.Controls.Add($btnScan)

    $btnImport = New-Object System.Windows.Forms.Button
    $btnImport.Text = 'Import DLL File...'
    $btnImport.Location = New-Object System.Drawing.Point(176, 640)
    $btnImport.Size = New-Object System.Drawing.Size(145, 32)
    $btnImport.BackColor = $bgBtn; $btnImport.ForeColor = $fgMain; $btnImport.FlatStyle = 'Flat'
    $btnImport.Add_Click({
        $ofd = New-Object System.Windows.Forms.OpenFileDialog
        $ofd.Filter = 'DLL files (*.dll)|*.dll'
        $ofd.Multiselect = $true
        if ($ofd.ShowDialog() -eq 'OK') {
            foreach ($f in $ofd.FileNames) {
                try { Import-ByoDllFile -SourcePath $f -TargetInstallDir $txtInst.Text -Log $appendLog | Out-Null }
                catch { & $appendLog "Import error: $($_.Exception.Message)" }
            }
            $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
            & $refreshDllList $res
        }
    })
    $form.Controls.Add($btnImport)

    $btnUpdate = New-Object System.Windows.Forms.Button
    $btnUpdate.Text = 'Update Releases'
    $btnUpdate.Location = New-Object System.Drawing.Point(456, 640)
    $btnUpdate.Size = New-Object System.Drawing.Size(155, 32)
    $btnUpdate.BackColor = $bgBtn; $btnUpdate.ForeColor = $fgMain; $btnUpdate.FlatStyle = 'Flat'
    $btnUpdate.Add_Click({
        try {
            $res = Invoke-InstallOrUpdate -TargetInstallDir $txtInst.Text -TargetGameDir $txtGame.Text -ArchChoice $CpuArch -Resolution $PresetRes -SelectedModules (& $getSelectedMods) -IsUpdateOnly $true -AutoCopyFoundDlls $false -Log $appendLog
            & $refreshDllList $res
            & $appendLog 'Update check completed.'
        } catch { & $appendLog "ERROR: $($_.Exception.Message)" }
    })
    $form.Controls.Add($btnUpdate)

    $btnInstall = New-Object System.Windows.Forms.Button
    $btnInstall.Text = 'Install / Apply'
    $btnInstall.Location = New-Object System.Drawing.Point(623, 640)
    $btnInstall.Size = New-Object System.Drawing.Size(165, 32)
    $btnInstall.BackColor = $bgBtn; $btnInstall.ForeColor = $fgMain; $btnInstall.FlatStyle = 'Flat'; $btnInstall.Font = $fontBold
    $btnInstall.Add_Click({
        try {
            $res = Invoke-InstallOrUpdate -TargetInstallDir $txtInst.Text -TargetGameDir $txtGame.Text -ArchChoice $CpuArch -Resolution $PresetRes -SelectedModules (& $getSelectedMods) -IsUpdateOnly $false -AutoCopyFoundDlls $true -Log $appendLog
            & $refreshDllList $res
            & $appendLog 'Install / Apply completed.'
        } catch { & $appendLog "ERROR: $($_.Exception.Message)" }
    })
    $form.Controls.Add($btnInstall)

    & $appendLog "Setup-LarperZ3n ready. Hardware: $($hw.CpuName) ($($hw.RecommendedArch)) / $($hw.GpuName) [$($hw.GpuTier)]."
    [void]$form.ShowDialog()
}
#endregion

#region Entry Point
$defaultMods = @($Manifest.modules | Where-Object { $_.defaultEnabled } | ForEach-Object { $_.id })
if ($NoPunkScaler) { $defaultMods = @($defaultMods | Where-Object { $_ -ne 'punkscaler' }) }

if ($CheckOnly -or $ScanOnly) {
    $hw = Get-HardwareProfile
    Write-Host "=== Hardware Profile ===" -ForegroundColor Cyan
    $hw | Format-List | Out-String | Write-Host

    if ($CheckOnly) {
        Write-Host "=== GitHub Releases API ===" -ForegroundColor Cyan
        $lz = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.larperzen.releasesLatestApi
        $pk = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.punkscaler.releasesLatestApi
        Write-Host ("LarperZ3n latest : " + $(if ($lz.Available) { $lz.TagName } else { "none ($($lz.Error))" }))
        Write-Host ("PUNKSCALER latest: " + $(if ($pk.Available) { $pk.TagName } else { "none ($($pk.Error))" }))
    }
    if ($ScanOnly) {
        Write-Host "=== BYO-DLL Local Scan ===" -ForegroundColor Cyan
        $scan = Find-LocalByoDlls -TargetInstallDir $InstallDir -SelectedModules $defaultMods -ExtraPaths $ExtraScanPaths
        $scan | Select-Object FileName, Status, TargetRelPath, InstalledVer, @{N='LocalCandidate';E={ if ($_.BestCandidate) { $_.BestCandidate.Path } else { '' } }} | Format-Table -AutoSize
    }
    exit 0
}

if ($DevMode) {
    Write-Host "Developer Mode: clone and build from source:" -ForegroundColor Cyan
    Write-Host "  git clone $($Manifest.repos.larperzen.repoUrl).git"
    Write-Host '  set RUSTFLAGS=-C target-cpu=x86-64-v3'
    Write-Host '  cargo build --profile znver3 --locked --bin larp'
    exit 0
}

if ($Unattended -or $Update) {
    $scan = Invoke-InstallOrUpdate -TargetInstallDir $InstallDir -TargetGameDir $GameDir -ArchChoice $CpuArch -Resolution $PresetRes -SelectedModules $defaultMods -IsUpdateOnly ([bool]$Update) -AutoCopyFoundDlls (-not $Update) -ExtraPaths $ExtraScanPaths
    $scan | Select-Object FileName, Status, TargetRelPath | Format-Table -AutoSize
    exit 0
}

Show-SetupGui
#endregion
