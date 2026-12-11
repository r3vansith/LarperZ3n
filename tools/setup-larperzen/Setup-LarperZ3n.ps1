<#
.SYNOPSIS
    Setup-LarperZ3n - Modular installer, launcher, config editor, and BYO-DLL scanner for LarperZ3n + optional PUNKSCALER.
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
    $cand = $ScriptDir
    foreach ($probe in @($ScriptDir, (Split-Path -Parent $ScriptDir), (Split-Path -Parent (Split-Path -Parent $ScriptDir)))) {
        if ($probe -and (Test-Path -LiteralPath (Join-Path $probe 'bin\larperzen.exe'))) {
            $cand = $probe
            break
        }
    }
    $InstallDir = $cand
}
if ([string]::IsNullOrWhiteSpace($GameDir)) {
    $geFile = Join-Path $InstallDir 'game-exe.txt'
    $gdFile = Join-Path $InstallDir 'game-dir.txt'
    if (Test-Path -LiteralPath $geFile) {
        $GameDir = (Get-Content -LiteralPath $geFile -Encoding UTF8 -TotalCount 1).Trim()
    } elseif (Test-Path -LiteralPath $gdFile) {
        $dirVal = (Get-Content -LiteralPath $gdFile -Encoding UTF8 -TotalCount 1).Trim()
        $candExe = Join-Path $dirVal 'game_scarlett_master.exe'
        $GameDir = if (Test-Path -LiteralPath $candExe) { $candExe } else { $dirVal }
    }
}

#region Hardware Detection
function Get-HardwareProfile {
    $cpu = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1
    $gpus = @(Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -and $_.Name -notmatch 'Microsoft Basic|Virtual' })
    $cpuName = if ($cpu) { $cpu.Name.Trim() } else { 'Unknown CPU' }
    $cores = if ($cpu -and $cpu.NumberOfCores) { [int]$cpu.NumberOfCores } else { 4 }
    $threads = if ($cpu -and $cpu.NumberOfLogicalProcessors) { [int]$cpu.NumberOfLogicalProcessors } else { $cores }

    $recommendedArch = 'x86-64-v3'
    if ($cpuName -match 'AMD\s+Ryzen.*?\b([56789]\d{3})\b' -or $cpuName -match 'EPYC\s+(7\d{2}3|9\d{3})') {
        $recommendedArch = 'znver3'
    }

    $primaryGpu = ($gpus | Sort-Object -Property AdapterRAM -Descending | Select-Object -First 1)
    $gpuName = if ($primaryGpu) { $primaryGpu.Name.Trim() } else { 'Unknown GPU' }
    $gpuTier = 'Other'
    if ($gpuName -match 'Radeon.*RX\s*9\d{3}|gfx120[01]') { $gpuTier = 'AMD-RDNA4' }
    elseif ($gpuName -match 'Radeon.*RX\s*7\d{3}|gfx110') { $gpuTier = 'AMD-RDNA3' }
    elseif ($gpuName -match 'AMD|Radeon') { $gpuTier = 'AMD-Other' }
    elseif ($gpuName -match 'NVIDIA|GeForce|RTX') { $gpuTier = 'NVIDIA' }
    elseif ($gpuName -match 'Intel|Arc') { $gpuTier = 'Intel' }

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

#region Validation, Hashing & INI Helpers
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
            return ($read -eq 2 -and $buf[0] -eq 0x4D -and $buf[1] -eq 0x5A)
        } finally { $fs.Dispose() }
    } catch { return $false }
}

function Get-FileSha256 {
    param([string]$FilePath)
    return (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-VersionTuple {
    param([string]$FilePath)
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($FilePath)
        if ($vi -and -not [string]::IsNullOrWhiteSpace($vi.FileVersion)) {
            $txt = $vi.FileVersion.Trim() -replace ',\s*', '.'
            return [PSCustomObject]@{ Text = $txt; Major = $vi.FileMajorPart; Minor = $vi.FileMinorPart; Build = $vi.FileBuildPart; Priv = $vi.FilePrivatePart }
        }
    } catch {}
    return [PSCustomObject]@{ Text = ''; Major = 0; Minor = 0; Build = 0; Priv = 0 }
}

function Parse-Sha256Sums {
    param([string]$Text)
    $map = @{}
    foreach ($line in ($Text -split "`r?`n")) {
        $t = $line.Trim()
        if ($t -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $map[[System.IO.Path]::GetFileName($Matches[2].Trim()).ToLowerInvariant()] = $Matches[1].ToLowerInvariant()
        }
    }
    return $map
}

function Read-IniFile {
    param([string]$Path)
    $data = [ordered]@{}
    if (-not (Test-Path -LiteralPath $Path)) { return $data }
    $sec = ''
    foreach ($line in (Get-Content -LiteralPath $Path -Encoding UTF8)) {
        $t = $line.Trim()
        if ($t -match '^\[([^\]]+)\]$') {
            $sec = $Matches[1].Trim()
            if (-not $data.Contains($sec)) { $data[$sec] = [ordered]@{} }
        } elseif ($t -match '^([^;=]+?)\s*=\s*(.*)$') {
            if (-not $data.Contains($sec)) { $data[$sec] = [ordered]@{} }
            $k = $Matches[1].Trim()
            $v = ($Matches[2] -replace '\s+;.*$', '').Trim()
            $data[$sec][$k] = $v
        }
    }
    return $data
}

function Set-IniValuesPreserving {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][hashtable]$Updates # @{ 'Section' = @{ 'Key' = 'Value' } }
    )
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $lines = [System.Collections.Generic.List[string]]::new()
    if (Test-Path -LiteralPath $Path) {
        $existing = @(Get-Content -LiteralPath $Path -Encoding UTF8)
        if ($existing.Count -gt 0) { $lines.AddRange([string[]]$existing) }
    }

    $remaining = @{}
    foreach ($s in $Updates.Keys) {
        $remaining[$s] = @{}
        foreach ($k in $Updates[$s].Keys) { $remaining[$s][$k] = [string]$Updates[$s][$k] }
    }

    $currSec = ''
    $secEndIndex = @{}
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $t = $lines[$i].Trim()
        if ($t -match '^\[([^\]]+)\]$') {
            $currSec = $Matches[1].Trim()
            $secEndIndex[$currSec] = $i
        } elseif ($currSec -and $t -match '^([^;=]+?)\s*=') {
            $k = $Matches[1].Trim()
            $secEndIndex[$currSec] = $i
            $secMatch = $remaining.Keys | Where-Object { $_ -ieq $currSec } | Select-Object -First 1
            if ($secMatch) {
                $keyMatch = $remaining[$secMatch].Keys | Where-Object { $_ -ieq $k } | Select-Object -First 1
                if ($keyMatch) {
                    $lines[$i] = "$k = $($remaining[$secMatch][$keyMatch])"
                    $remaining[$secMatch].Remove($keyMatch)
                }
            }
        }
    }

    foreach ($s in @($remaining.Keys)) {
        if ($remaining[$s].Count -eq 0) { continue }
        $existingSec = $secEndIndex.Keys | Where-Object { $_ -ieq $s } | Select-Object -First 1
        if ($existingSec) {
            $insertAt = $secEndIndex[$existingSec] + 1
            foreach ($k in $remaining[$s].Keys) {
                $lines.Insert($insertAt, "$k = $($remaining[$s][$k])")
                $insertAt++
            }
        } else {
            if ($lines.Count -gt 0 -and $lines[$lines.Count - 1].Trim() -ne '') { $lines.Add('') }
            $lines.Add("[$s]")
            foreach ($k in $remaining[$s].Keys) {
                $lines.Add("$k = $($remaining[$s][$k])")
            }
        }
    }

    [System.IO.File]::WriteAllText($Path, ($lines -join "`r`n") + "`r`n", [System.Text.UTF8Encoding]::new($false))
}
#endregion

#region GitHub Releases API
function Get-LatestGitHubRelease {
    param([string]$ApiUrl)
    try {
        $rel = Invoke-RestMethod -Uri $ApiUrl -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.1'; 'Accept' = 'application/vnd.github+json' } -TimeoutSec 20
        return [PSCustomObject]@{ Available = $true; TagName = $rel.tag_name; Name = $rel.name; PublishedAt = $rel.published_at; HtmlUrl = $rel.html_url; Assets = @($rel.assets); Error = $null }
    } catch {
        return [PSCustomObject]@{ Available = $false; TagName = $null; Name = $null; PublishedAt = $null; HtmlUrl = $null; Assets = @(); Error = $_.Exception.Message }
    }
}

function Invoke-VerifiedReleaseDownload {
    param($Release, [string]$AssetName, [string]$DestinationPath, [hashtable]$ChecksumMap, [scriptblock]$Log = { param($m) Write-Host $m })
    $asset = $Release.Assets | Where-Object { $_.name -ieq $AssetName } | Select-Object -First 1
    if (-not $asset) { throw "Asset '$AssetName' not found in release $($Release.TagName)." }
    $tmpPath = "$DestinationPath.download"
    $parent = Split-Path -Parent $DestinationPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    & $Log "Downloading $AssetName ($($Release.TagName))..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpPath -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.1' } -TimeoutSec 120
    $actualHash = Get-FileSha256 -FilePath $tmpPath
    $key = $AssetName.ToLowerInvariant()
    if ($ChecksumMap -and $ChecksumMap.ContainsKey($key)) {
        if ($actualHash -ne $ChecksumMap[$key]) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for ${AssetName}: expected $($ChecksumMap[$key]), got $actualHash"
        }
        & $Log "SHA-256 verified OK: $AssetName ($($actualHash.Substring(0, 12))...)"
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
    $steamPaths += 'C:\Program Files (x86)\Steam', 'C:\Program Files\Steam'
    foreach ($sp in ($steamPaths | Select-Object -Unique)) {
        $vdf = Join-Path $sp 'steamapps\libraryfolders.vdf'
        if (Test-Path -LiteralPath $vdf) {
            try {
                $content = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8
                foreach ($m in [regex]::Matches($content, '"path"\s+"([^"]+)"')) {
                    $common = Join-Path ($m.Groups[1].Value.Replace('\\', '\')) 'steamapps\common'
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
    foreach ($r in (Get-SteamLibraryRoots)) { if (Test-Path -LiteralPath $r) { [void]$set.Add($r) } }
    foreach ($r in $Manifest.scanRoots) { if (Test-Path -LiteralPath $r) { [void]$set.Add($r) } }
    foreach ($r in $ExtraPaths) { if ($r -and (Test-Path -LiteralPath $r)) { [void]$set.Add($r) } }
    return @($set)
}

function Get-RequiredByoDlls {
    param([string[]]$SelectedModules)
    $needed = @()
    foreach ($dll in $Manifest.byoDlls) {
        foreach ($mod in $dll.requiredBy) {
            if ($SelectedModules -contains $mod) { $needed += $dll; break }
        }
    }
    return $needed
}

function Find-LocalByoDlls {
    param([string]$TargetInstallDir, [string[]]$SelectedModules, [string[]]$ExtraPaths = @(), [int]$MaxDepth = 5, [scriptblock]$Log = { param($m) Write-Host $m })
    $required = Get-RequiredByoDlls -SelectedModules $SelectedModules
    $results = [ordered]@{}
    $wantedNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

    foreach ($dll in $required) {
        $destFull = Join-Path $TargetInstallDir $dll.targetRelPath
        $installed = Test-PeBinary -FilePath $destFull -MinSizeBytes ([long]$dll.minSizeBytes)
        $verTxt = if ($installed) { (Get-VersionTuple $destFull).Text } else { '' }
        $results[$dll.fileName.ToLowerInvariant()] = [PSCustomObject]@{
            FileName       = $dll.fileName
            TargetRelPath  = $dll.targetRelPath
            TargetFullPath = $destFull
            Vendor         = $dll.vendor
            Optional       = [bool]$dll.optional
            MinSizeBytes   = [long]$dll.minSizeBytes
            Status         = if ($installed) { 'Installed' } else { 'Missing' }
            InstalledVer   = $verTxt
            BestCandidate  = $null
            Candidates     = [System.Collections.Generic.List[object]]::new()
        }
        if (-not $installed) { [void]$wantedNames.Add($dll.fileName) }
    }

    if ($wantedNames.Count -eq 0) {
        & $Log "All required BYO-DLLs are present in $TargetInstallDir."
        return @($results.Values)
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
            $entry.BestCandidate = ($entry.Candidates | Sort-Object -Property SortKey -Descending | Select-Object -First 1)
            $entry.Status = 'FoundLocal'
        }
    }
    return @($results.Values)
}

function Import-ByoDllFile {
    param([string]$SourcePath, [string]$TargetInstallDir, [scriptblock]$Log = { param($m) Write-Host $m })
    $fn = [System.IO.Path]::GetFileName($SourcePath)
    $spec = $Manifest.byoDlls | Where-Object { $_.fileName -ieq $fn } | Select-Object -First 1
    if (-not $spec) { throw "Unrecognized DLL '$fn'." }
    if (-not (Test-PeBinary -FilePath $SourcePath -MinSizeBytes ([long]$spec.minSizeBytes))) {
        throw "'$fn' failed PE header (MZ) or minimum size validation."
    }
    $destFull = Join-Path $TargetInstallDir $spec.targetRelPath
    $parent = Split-Path -Parent $destFull
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Copy-Item -LiteralPath $SourcePath -Destination $destFull -Force
    $hash = Get-FileSha256 -FilePath $destFull
    $ver = (Get-VersionTuple -FilePath $destFull).Text
    $verLabel = if ($ver) { "v$ver" } else { 'no-ver' }
    & $Log "Imported $fn -> $($spec.targetRelPath) ($verLabel, SHA-256: $($hash.Substring(0, 12))...)"
    return [PSCustomObject]@{ FileName = $fn; Target = $spec.targetRelPath; Version = $ver; Sha256 = $hash }
}
#endregion

#region Presets & Launchers
function Write-SafeOptiScalerPreset {
    param([string]$TargetInstallDir, [bool]$EnableDlssgXeFg = $true, [scriptblock]$Log = { param($m) Write-Host $m })
    $iniPath = Join-Path $TargetInstallDir 'bin\OptiScaler.ini'
    if (Test-Path -LiteralPath $iniPath) {
        $bak = "$iniPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $iniPath -Destination $bak -Force
        & $Log "Backed up OptiScaler.ini -> $(Split-Path -Leaf $bak)"
    }
    $updates = @{
        'Spoofing'  = @{ 'Dxgi' = 'false' }
        'Upscalers' = @{ 'Dx12Upscaler' = 'ffx' }
        'OpenRR'    = @{ 'RrBackend' = 'openrr'; 'Fp8' = 'true'; 'NrBackend' = 'off'; 'AmdGraphicsWait' = '0' }
        'Mochizuki' = @{ 'MochizukiRenoIntensity' = 'auto'; 'MochizukiRenoLocalTone' = 'auto' }
        'FrameGen'  = @{
            'Enabled'            = if ($EnableDlssgXeFg) { 'true' } else { 'false' }
            'FGInput'            = if ($EnableDlssgXeFg) { 'Upscaler' } else { 'auto' }
            'FGOutput'           = if ($EnableDlssgXeFg) { 'FlipMeter' } else { 'auto' }
            'FGNvngxReplacement' = if ($EnableDlssgXeFg) { 'DLSSG-XeFG' } else { 'auto' }
        }
        'FlipMeter' = @{ 'InterpolationCount' = '3' }
        'DLSSG'     = @{ 'UseGamesReflexMarkers' = 'auto'; 'OverrideInterpolationCount' = 'auto'; 'OverrideForceDMFG' = 'auto'; 'ForceDMFG' = 'auto' }
        'fakenvapi' = @{ 'ForceLatencyFlex' = 'auto'; 'ForceReflex' = 'auto' }
    }
    Set-IniValuesPreserving -Path $iniPath -Updates $updates
    & $Log "Applied RDNA 4 preset to bin\OptiScaler.ini (Dxgi=false, OpenRR FP8)"
}

function Write-SafeSettingsPreset {
    param([string]$TargetInstallDir, [string]$Resolution = '1920x1080', [bool]$UseOpenRR = $true, [switch]$ForceOverwrite, [scriptblock]$Log = { param($m) Write-Host $m })
    $settingsPath = Join-Path $TargetInstallDir 'data\7952987A\settings.ini'
    if ((Test-Path -LiteralPath $settingsPath) -and -not $ForceOverwrite) {
        & $Log "Preserved existing data\7952987A\settings.ini."
        return
    }
    if (Test-Path -LiteralPath $settingsPath) {
        $bak = "$settingsPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $settingsPath -Destination $bak -Force
        & $Log "Backed up settings.ini -> $(Split-Path -Leaf $bak)"
    }
    $upscaler = if ($UseOpenRR) { 'dlss-rr' } else { 'fsr' }
    $updates = @{
        'picture' = @{
            'resolution'          = $Resolution
            'upscaler'            = $upscaler
            'upscaler_mode'       = 'ultra quality'
            'upscaler_sharpening' = 'off'
            'frame_generation'    = 'off'
            'reflex'              = 'off'
            'antilag2'            = 'off'
            'sync_interval'       = '0'
            'borderless'          = 'on'
            'nvapi_cvv'           = 'off'
        }
        'untested' = @{
            'desired_fps'                 = '30'
            'global_illumination_quality' = 'high'
            'local_shadow_quality'        = 'ultra'
            'mirror_quality'              = 'high'
            'reflection_quality'          = 'ultra'
            'texture_quality'             = 'high'
            'bvh_quality'                 = 'low'
            'rt_directional_shadows'      = 'low'
            'rt_local_shadows'            = 'low'
            'rt_dynamic_shadows'          = 'off'
            'shadow_long_shadows'         = 'off'
            'shadow_particle_shadows'     = 'off'
            'shadow_soft_shadows'         = 'high'
            'lod_scale'                   = '0.75'
            'grass_lod'                   = '0.5'
            'small_cull_threshold'        = '2'
        }
    }
    Set-IniValuesPreserving -Path $settingsPath -Updates $updates
    & $Log "Applied RDNA 4 preset to data\7952987A\settings.ini ($Resolution, upscaler=$upscaler)"
}

function Write-CleanLaunchers {
    param([string]$TargetInstallDir, [scriptblock]$Log = { param($m) Write-Host $m })
    $binDir = Join-Path $TargetInstallDir 'bin'
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    $launcherPath = Join-Path $binDir 'launch-larperzen.ps1'
    if (-not (Test-Path -LiteralPath $launcherPath)) {
        $launcherPs1 = @'
param([switch]$Intro, [switch]$SeriesS, [switch]$NoPunkScaler, [string]$Res = '1920x1080')
$ErrorActionPreference = 'Stop'
$bin  = $PSScriptRoot
$here = Split-Path -Parent $bin
$gameExeFile = Join-Path $here 'game-exe.txt'
$gameFile    = Join-Path $here 'game-dir.txt'
$title = ''
if (Test-Path -LiteralPath $gameExeFile) {
    $title = (Get-Content -LiteralPath $gameExeFile -Encoding UTF8 -TotalCount 1).Trim()
} elseif (Test-Path -LiteralPath $gameFile) {
    $gameDir = (Get-Content -LiteralPath $gameFile -Encoding UTF8 -TotalCount 1).Trim()
    $title   = Join-Path $gameDir 'game_scarlett_master.exe'
} else {
    throw "Missing game-exe.txt / game-dir.txt in $here. Select your game .exe in Setup-LarperZ3n."
}
if (-not (Test-Path -LiteralPath $title -PathType Leaf)) { throw "Game executable not found: $title" }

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

$env:LARP_CACHE_DIR         = Join-Path $here 'cache'
$env:LARP_DATA_DIR          = Join-Path $here 'data'
$env:LARP_FSR_PATH          = Join-Path $bin  'fsr'
$env:LARP_DLSS_PATH         = Join-Path $bin  'dlss'
$env:LARP_XESS_PATH         = Join-Path $bin  'xess'
$env:LARP_RESOLUTION        = $Res
$env:LARP_DISPLAY_MODE      = 'borderless'
$env:LARP_SKIP_INTRO        = '1'
$env:LARP_SUBRENDER_WORKERS = [string]$subWorkers
$env:LARP_DSTORAGE_WORKERS  = '4'
$env:LARP_FG_HUDLESS        = '1'
$env:LARP_KILLS_GO_ON       = 'all'
$env:LARP_NO_ADVISOR        = '1'
$env:LARP_LOG               = 'info'

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force -Path $env:LARP_CACHE_DIR, $env:LARP_DATA_DIR, $logs | Out-Null
$log = Join-Path $logs ("play-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$exe = Join-Path $bin 'larperzen.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "Missing $exe." }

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
if (Test-Path -LiteralPath "$log.err") { Get-Content -LiteralPath "$log.err" | Add-Content -LiteralPath $log; Remove-Item -LiteralPath "$log.err" -Force }
Copy-Item -LiteralPath $log -Destination (Join-Path $logs 'play.log') -Force
exit $exitCode
'@
        [System.IO.File]::WriteAllText($launcherPath, $launcherPs1, [System.Text.UTF8Encoding]::new($false))
    }
    $cmd1080 = "@echo off`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0bin\launch-larperzen.ps1`" -Res 1920x1080 %*`r`nif errorlevel 1 pause`r`n"
    $cmd1440 = "@echo off`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0bin\launch-larperzen.ps1`" -Res 2560x1440 %*`r`nif errorlevel 1 pause`r`n"
    [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'Play-LarperZ3n-1080p.cmd'), $cmd1080, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'Play-LarperZ3n-1440p.cmd'), $cmd1440, [System.Text.UTF8Encoding]::new($false))
    & $Log "Launchers ready: Play-LarperZ3n-1080p.cmd, Play-LarperZ3n-1440p.cmd"
}

function Invoke-InstallOrUpdate {
    param([string]$TargetInstallDir, [string]$TargetGameDir, [string]$ArchChoice, [string]$Resolution, [string[]]$SelectedModules, [bool]$IsUpdateOnly = $false, [bool]$AutoCopyFoundDlls = $true, [string[]]$ExtraPaths = @(), [scriptblock]$Log = { param($m) Write-Host $m })
    $hw = Get-HardwareProfile
    $arch = if ($ArchChoice -eq 'auto') { $hw.RecommendedArch } else { $ArchChoice }
    $binDir = Join-Path $TargetInstallDir 'bin'
    New-Item -ItemType Directory -Force -Path $TargetInstallDir, $binDir | Out-Null

    if (-not [string]::IsNullOrWhiteSpace($TargetGameDir)) {
        $trimmed = $TargetGameDir.Trim()
        if ((Test-Path -LiteralPath $trimmed -PathType Leaf) -and $trimmed.EndsWith('.exe', [System.StringComparison]::OrdinalIgnoreCase)) {
            $parentDir = Split-Path -Parent $trimmed
            [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'game-exe.txt'), $trimmed, [System.Text.UTF8Encoding]::new($false))
            [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'game-dir.txt'), $parentDir, [System.Text.UTF8Encoding]::new($false))
            & $Log "Saved game-exe.txt -> $trimmed"
        } else {
            [System.IO.File]::WriteAllText((Join-Path $TargetInstallDir 'game-dir.txt'), $trimmed, [System.Text.UTF8Encoding]::new($false))
            & $Log "Saved game-dir.txt -> $trimmed"
        }
    }

    $verFile = Join-Path $TargetInstallDir '.larperzen-version.json'
    $localVer = if (Test-Path -LiteralPath $verFile) { Get-Content -LiteralPath $verFile -Raw -Encoding UTF8 | ConvertFrom-Json } else { [PSCustomObject]@{ larperzen = ''; punkscaler = ''; arch = $arch } }

    $lzRel = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.larperzen.releasesLatestApi
    if ($lzRel.Available) {
        if (-not ($IsUpdateOnly -and $localVer.larperzen -eq $lzRel.TagName)) {
            $sums = @{}
            $sumAsset = $lzRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.larperzen.checksumAsset } | Select-Object -First 1
            if ($sumAsset) { $sums = Parse-Sha256Sums -Text ((Invoke-WebRequest -Uri $sumAsset.browser_download_url -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.1' } -TimeoutSec 30).Content) }
            Invoke-VerifiedReleaseDownload -Release $lzRel -AssetName $Manifest.repos.larperzen.assets.$arch -DestinationPath (Join-Path $binDir 'larperzen.exe') -ChecksumMap $sums -Log $Log | Out-Null
            if ($lzRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.larperzen.assets.sdl3 }) {
                Invoke-VerifiedReleaseDownload -Release $lzRel -AssetName $Manifest.repos.larperzen.assets.sdl3 -DestinationPath (Join-Path $binDir 'SDL3.dll') -ChecksumMap $sums -Log $Log | Out-Null
            }
            $localVer.larperzen = $lzRel.TagName; $localVer.arch = $arch
        } else { & $Log "LarperZ3n is up to date ($($lzRel.TagName))." }
    } else { & $Log "LarperZ3n Release not published yet ($($lzRel.Error))." }

    if ($SelectedModules -contains 'punkscaler') {
        $pkRel = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.punkscaler.releasesLatestApi
        if ($pkRel.Available) {
            if (-not ($IsUpdateOnly -and $localVer.punkscaler -eq $pkRel.TagName)) {
                $pkSums = @{}
                $pkSumAsset = $pkRel.Assets | Where-Object { $_.name -ieq $Manifest.repos.punkscaler.checksumAsset } | Select-Object -First 1
                if ($pkSumAsset) { $pkSums = Parse-Sha256Sums -Text ((Invoke-WebRequest -Uri $pkSumAsset.browser_download_url -Headers @{ 'User-Agent' = 'Setup-LarperZ3n/1.1' } -TimeoutSec 30).Content) }
                Invoke-VerifiedReleaseDownload -Release $pkRel -AssetName $Manifest.repos.punkscaler.assets.proxy -DestinationPath (Join-Path $binDir 'winmm.dll') -ChecksumMap $pkSums -Log $Log | Out-Null
                $localVer.punkscaler = $pkRel.TagName
            } else { & $Log "PUNKSCALER is up to date ($($pkRel.TagName))." }
        } else { & $Log "PUNKSCALER Release not published yet ($($pkRel.Error))." }
        if (-not $IsUpdateOnly) { Write-SafeOptiScalerPreset -TargetInstallDir $TargetInstallDir -EnableDlssgXeFg ($SelectedModules -contains 'dlssg_xefg') -Log $Log }
    }

    if ($SelectedModules -contains 'preset_rdna4') {
        Write-SafeSettingsPreset -TargetInstallDir $TargetInstallDir -Resolution $Resolution -UseOpenRR ($SelectedModules -contains 'openrr_fp8') -ForceOverwrite:(-not $IsUpdateOnly) -Log $Log
    }
    if (-not $IsUpdateOnly) { Write-CleanLaunchers -TargetInstallDir $TargetInstallDir -Log $Log }

    $scanResults = Find-LocalByoDlls -TargetInstallDir $TargetInstallDir -SelectedModules $SelectedModules -ExtraPaths $ExtraPaths -Log $Log
    foreach ($item in $scanResults) {
        if ($item.Status -eq 'FoundLocal' -and $AutoCopyFoundDlls -and $item.BestCandidate) {
            $imp = Import-ByoDllFile -SourcePath $item.BestCandidate.Path -TargetInstallDir $TargetInstallDir -Log $Log
            $item.Status = 'Installed'
            $item.InstalledVer = $imp.Version
        }
    }
    $localVer | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $verFile -Encoding UTF8
    return $scanResults
}
#endregion

#region WinForms GUI (Tonal Graphite, DWM Dark + Sharp Corners, Resizable, 3 Tabs + Play)
function Enable-DwmGraphiteWindow {
    param([IntPtr]$Handle)
    if (-not ('DwmHelper' -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class DwmHelper {
    [DllImport("dwmapi.dll")]
    public static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);
}
"@
    }
    try {
        $dark = 1
        [void][DwmHelper]::DwmSetWindowAttribute($Handle, 20, [ref]$dark, 4) # DWMWA_USE_IMMERSIVE_DARK_MODE
        $corner = 3 # DWMWCP_ROUNDSMALL (subtle micro-rounding; use 1 for sharp 90-deg)
        [void][DwmHelper]::DwmSetWindowAttribute($Handle, 33, [ref]$corner, 4)
        $border = 0x002E2E2E # BGR
        [void][DwmHelper]::DwmSetWindowAttribute($Handle, 34, [ref]$border, 4)
    } catch {}
}

function Show-SetupGui {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    [System.Windows.Forms.Application]::EnableVisualStyles()

    $hw = Get-HardwareProfile

    # Palette: matte tonal graphite
    $cBgWin    = [System.Drawing.Color]::FromArgb(21, 21, 21)
    $cBgCard   = [System.Drawing.Color]::FromArgb(28, 28, 28)
    $cBgCtrl   = [System.Drawing.Color]::FromArgb(34, 34, 34)
    $cBgBtn    = [System.Drawing.Color]::FromArgb(44, 44, 44)
    $cBgBtnAct = [System.Drawing.Color]::FromArgb(56, 56, 56)
    $cBorder   = [System.Drawing.Color]::FromArgb(50, 50, 50)
    $cBorderHi = [System.Drawing.Color]::FromArgb(78, 78, 78)
    $cFgMain   = [System.Drawing.Color]::FromArgb(232, 232, 232)
    $cFgMuted  = [System.Drawing.Color]::FromArgb(156, 156, 156)

    $fUi   = New-Object System.Drawing.Font('Segoe UI', 9.25)
    $fBold = New-Object System.Drawing.Font('Segoe UI', 9.25, [System.Drawing.FontStyle]::Bold)
    $fSec  = New-Object System.Drawing.Font('Segoe UI', 8.5, [System.Drawing.FontStyle]::Bold)
    $fMono = New-Object System.Drawing.Font('Consolas', 8.5)

    $newFlatBtn = {
        param([string]$Text, [int]$W = 130, [int]$H = 30, [bool]$Primary = $false)
        $b = New-Object System.Windows.Forms.Button
        $b.Text = $Text
        $b.Size = New-Object System.Drawing.Size($W, $H)
        $b.FlatStyle = 'Flat'
        $b.BackColor = if ($Primary) { $cBgBtnAct } else { $cBgBtn }
        $b.ForeColor = $cFgMain
        $b.Font = if ($Primary) { $fBold } else { $fUi }
        $b.FlatAppearance.BorderColor = if ($Primary) { $cBorderHi } else { $cBorder }
        $b.FlatAppearance.BorderSize = 1
        $b.FlatAppearance.MouseOverBackColor = [System.Drawing.Color]::FromArgb(66, 66, 66)
        $b.Cursor = [System.Windows.Forms.Cursors]::Hand
        return $b
    }

    $newDarkCombo = {
        param([string[]]$Items, [int]$W = 0)
        $c = New-Object System.Windows.Forms.ComboBox
        $c.DropDownStyle = 'DropDownList'
        $c.FlatStyle = 'Flat'
        $c.BackColor = $cBgCtrl
        $c.ForeColor = $cFgMain
        $c.DrawMode = 'OwnerDrawFixed'
        $c.ItemHeight = 20
        if ($W -gt 0) { $c.Width = $W } else { $c.Dock = 'Fill' }
        [void]$c.Items.AddRange($Items)
        $c.Add_DrawItem({
            param($sender, $e)
            if ($e.Index -lt 0) { return }
            $isSel = (($e.State -band [System.Windows.Forms.DrawItemState]::Selected) -ne 0) -and (($e.State -band [System.Windows.Forms.DrawItemState]::ComboBoxEdit) -eq 0)
            $bg = if ($isSel) { [System.Drawing.Color]::FromArgb(58, 58, 58) } else { [System.Drawing.Color]::FromArgb(34, 34, 34) }
            $brBg = New-Object System.Drawing.SolidBrush($bg)
            $brFg = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(236, 236, 236))
            $e.Graphics.FillRectangle($brBg, $e.Bounds)
            $txt = $sender.GetItemText($sender.Items[$e.Index])
            $rect = New-Object System.Drawing.RectangleF(($e.Bounds.X + 6), ($e.Bounds.Y + 2), ($e.Bounds.Width - 10), ($e.Bounds.Height - 2))
            $e.Graphics.DrawString($txt, $e.Font, $brFg, $rect)
            $brBg.Dispose(); $brFg.Dispose()
        })
        return $c
    }

    $setComboVal = {
        param($Combo, [string]$Val)
        if ([string]::IsNullOrWhiteSpace($Val)) { $Combo.SelectedIndex = -1; return }
        $idx = -1
        for ($j = 0; $j -lt $Combo.Items.Count; $j++) {
            if ([string]$Combo.Items[$j] -ieq $Val) { $idx = $j; break }
        }
        if ($idx -lt 0) { $idx = $Combo.Items.Add($Val) }
        $Combo.SelectedIndex = $idx
    }

    $newCard = {
        param([string]$Title)
        $p = New-Object System.Windows.Forms.Panel
        $p.BackColor = $cBgCard
        $p.Padding = New-Object System.Windows.Forms.Padding(12, 28, 12, 10)
        $p.Add_Paint({
            param($s, $e)
            $pen = New-Object System.Drawing.Pen($cBorder, 1)
            $e.Graphics.DrawRectangle($pen, 0, 0, $s.Width - 1, $s.Height - 1)
            $pen.Dispose()
        })
        $p.Add_Resize({ param($s, $e) $s.Invalidate() })
        $lbl = New-Object System.Windows.Forms.Label
        $lbl.UseMnemonic = $false
        $lbl.Text = $Title.ToUpperInvariant()
        $lbl.Font = $fSec
        $lbl.ForeColor = $cFgMuted
        $lbl.Location = New-Object System.Drawing.Point(12, 7)
        $lbl.AutoSize = $true
        $p.Controls.Add($lbl)
        return $p
    }

    $form = New-Object System.Windows.Forms.Form
    $form.Text = 'LarperZ3n Launcher & Setup'
    $form.Size = New-Object System.Drawing.Size(980, 760)
    $form.MinimumSize = New-Object System.Drawing.Size(860, 640)
    $form.StartPosition = 'CenterScreen'
    $form.BackColor = $cBgWin
    $form.ForeColor = $cFgMain
    $form.Font = $fUi
    $form.FormBorderStyle = 'Sizable'
    $form.MaximizeBox = $true
    $form.Add_HandleCreated({ Enable-DwmGraphiteWindow -Handle $form.Handle })

    # Top Header + Custom Flat Tab Bar
    $topBar = New-Object System.Windows.Forms.Panel
    $topBar.Dock = 'Top'
    $topBar.Height = 68
    $topBar.BackColor = $cBgCard
    $topBar.Padding = New-Object System.Windows.Forms.Padding(14, 8, 14, 0)
    $topBar.Add_Paint({
        param($s, $e)
        $pen = New-Object System.Drawing.Pen($cBorder, 1)
        $e.Graphics.DrawLine($pen, 0, $s.Height - 1, $s.Width, $s.Height - 1)
        $pen.Dispose()
    })
    $form.Controls.Add($topBar)

    $lblHw = New-Object System.Windows.Forms.Label
    $lblHw.Text = "CPU: $($hw.CpuName) ($($hw.PhysicalCores)c/$($hw.LogicalThreads)t -> $($hw.RecommendedArch))   |   GPU: $($hw.GpuName) [$($hw.GpuTier)]"
    $lblHw.Dock = 'Top'
    $lblHw.Height = 22
    $lblHw.ForeColor = $cFgMuted
    $topBar.Controls.Add($lblHw)

    $tabBar = New-Object System.Windows.Forms.FlowLayoutPanel
    $tabBar.Dock = 'Bottom'
    $tabBar.Height = 36
    $tabBar.FlowDirection = 'LeftToRight'
    $tabBar.BackColor = $cBgCard
    $tabBar.Padding = New-Object System.Windows.Forms.Padding(0, 4, 0, 0)
    $topBar.Controls.Add($tabBar)

    $tabContent = New-Object System.Windows.Forms.Panel
    $tabContent.Dock = 'Fill'
    $tabContent.BackColor = $cBgWin
    $tabContent.Padding = New-Object System.Windows.Forms.Padding(14, 12, 14, 12)
    $form.Controls.Add($tabContent)
    $tabContent.BringToFront()

    # 3 Pages
    $pageMain = New-Object System.Windows.Forms.Panel; $pageMain.Dock = 'Fill'; $pageMain.BackColor = $cBgWin
    $pageF10  = New-Object System.Windows.Forms.Panel; $pageF10.Dock  = 'Fill'; $pageF10.BackColor  = $cBgWin; $pageF10.Visible  = $false
    $pageOpti = New-Object System.Windows.Forms.Panel; $pageOpti.Dock = 'Fill'; $pageOpti.BackColor = $cBgWin; $pageOpti.Visible = $false
    $tabContent.Controls.AddRange(@($pageMain, $pageF10, $pageOpti))

    $btnTabMain = & $newFlatBtn 'Instalador y Play' 155 30 $true
    $btnTabF10  = & $newFlatBtn 'F10 / settings.ini' 155 30 $false
    $btnTabOpti = & $newFlatBtn 'PUNKSCALER / OptiScaler.ini' 205 30 $false
    $btnTabMain.Margin = New-Object System.Windows.Forms.Padding(0, 0, 6, 0)
    $btnTabF10.Margin  = New-Object System.Windows.Forms.Padding(0, 0, 6, 0)
    $btnTabOpti.Margin = New-Object System.Windows.Forms.Padding(0, 0, 6, 0)
    $tabBar.Controls.AddRange(@($btnTabMain, $btnTabF10, $btnTabOpti))

    $switchTab = {
        param([string]$Key)
        $pageMain.Visible = ($Key -eq 'main')
        $pageF10.Visible  = ($Key -eq 'f10')
        $pageOpti.Visible = ($Key -eq 'opti')
        foreach ($pair in @(@($btnTabMain, 'main'), @($btnTabF10, 'f10'), @($btnTabOpti, 'opti'))) {
            $active = ($pair[1] -eq $Key)
            $pair[0].BackColor = if ($active) { $cBgBtnAct } else { $cBgCard }
            $pair[0].FlatAppearance.BorderColor = if ($active) { $cBorderHi } else { $cBorder }
            $pair[0].Font = if ($active) { $fBold } else { $fUi }
        }
    }

    # ==================== TAB 1: INSTALADOR Y PLAY ====================
    $mainLayout = New-Object System.Windows.Forms.TableLayoutPanel
    $mainLayout.Dock = 'Fill'
    $mainLayout.ColumnCount = 1
    $mainLayout.RowCount = 5
    [void]$mainLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 82)))   # Paths
    [void]$mainLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 148)))  # Modules
    [void]$mainLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 62)))   # BYO-DLL Grid
    [void]$mainLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 38)))   # Log
    [void]$mainLayout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 52)))   # Action + Play Bar
    $pageMain.Controls.Add($mainLayout)

    # Row 0: Paths
    $pathsGrid = New-Object System.Windows.Forms.TableLayoutPanel
    $pathsGrid.Dock = 'Fill'; $pathsGrid.ColumnCount = 3; $pathsGrid.RowCount = 2; $pathsGrid.BackColor = $cBgWin
    [void]$pathsGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 115)))
    [void]$pathsGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 100)))
    [void]$pathsGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 96)))
    [void]$pathsGrid.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 50)))
    [void]$pathsGrid.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 50)))

    $lblInst = New-Object System.Windows.Forms.Label; $lblInst.Text = 'Install Folder:'; $lblInst.Dock = 'Fill'; $lblInst.TextAlign = 'MiddleLeft'
    $txtInst = New-Object System.Windows.Forms.TextBox; $txtInst.Text = $InstallDir; $txtInst.Dock = 'Fill'; $txtInst.BackColor = $cBgCtrl; $txtInst.ForeColor = $cFgMain; $txtInst.BorderStyle = 'FixedSingle'; $txtInst.Margin = New-Object System.Windows.Forms.Padding(0, 6, 8, 6)
    $btnInst = & $newFlatBtn 'Browse...' 88 26 $false; $btnInst.Dock = 'Fill'; $btnInst.Margin = New-Object System.Windows.Forms.Padding(0, 5, 0, 5)

    $lblGame = New-Object System.Windows.Forms.Label; $lblGame.Text = 'Game .exe:'; $lblGame.Dock = 'Fill'; $lblGame.TextAlign = 'MiddleLeft'
    $txtGame = New-Object System.Windows.Forms.TextBox; $txtGame.Text = $GameDir; $txtGame.Dock = 'Fill'; $txtGame.BackColor = $cBgCtrl; $txtGame.ForeColor = $cFgMain; $txtGame.BorderStyle = 'FixedSingle'; $txtGame.Margin = New-Object System.Windows.Forms.Padding(0, 6, 8, 6)
    $btnGame = & $newFlatBtn 'Select .exe' 88 26 $false; $btnGame.Dock = 'Fill'; $btnGame.Margin = New-Object System.Windows.Forms.Padding(0, 5, 0, 5)

    $pathsGrid.Controls.Add($lblInst, 0, 0); $pathsGrid.Controls.Add($txtInst, 1, 0); $pathsGrid.Controls.Add($btnInst, 2, 0)
    $pathsGrid.Controls.Add($lblGame, 0, 1); $pathsGrid.Controls.Add($txtGame, 1, 1); $pathsGrid.Controls.Add($btnGame, 2, 1)
    $mainLayout.Controls.Add($pathsGrid, 0, 0)

    $btnInst.Add_Click({
        $fbd = New-Object System.Windows.Forms.FolderBrowserDialog; $fbd.SelectedPath = $txtInst.Text
        if ($fbd.ShowDialog() -eq 'OK') { $txtInst.Text = $fbd.SelectedPath }
    })
    $btnGame.Add_Click({
        $ofd = New-Object System.Windows.Forms.OpenFileDialog
        $ofd.Title = 'Select Game Executable (.exe)'
        $ofd.Filter = 'Game executable (*.exe)|*.exe|All files (*.*)|*.*'
        if ($txtGame.Text) {
            if (Test-Path -LiteralPath $txtGame.Text -PathType Leaf) { $ofd.InitialDirectory = Split-Path -Parent $txtGame.Text }
            elseif (Test-Path -LiteralPath $txtGame.Text -PathType Container) { $ofd.InitialDirectory = $txtGame.Text }
        }
        if ($ofd.ShowDialog() -eq 'OK') { $txtGame.Text = $ofd.FileName }
    })

    # Row 1: Modules (2 columns so it stays compact)
    $cardMods = & $newCard 'Modules & F10 Technologies'
    $cardMods.Dock = 'Fill'; $cardMods.Margin = New-Object System.Windows.Forms.Padding(0, 4, 0, 6)
    $modsGrid = New-Object System.Windows.Forms.TableLayoutPanel
    $modsGrid.Dock = 'Fill'; $modsGrid.ColumnCount = 2; $modsGrid.RowCount = 3; $modsGrid.BackColor = $cBgCard
    [void]$modsGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
    [void]$modsGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
    $checkBoxes = @{}
    $idx = 0
    foreach ($mod in $Manifest.modules) {
        $cb = New-Object System.Windows.Forms.CheckBox
        $cb.Text = $mod.label
        $cb.Checked = [bool]$mod.defaultEnabled
        $cb.Dock = 'Fill'; $cb.ForeColor = $cFgMain; $cb.BackColor = $cBgCard
        $modsGrid.Controls.Add($cb, ($idx % 2), [math]::Floor($idx / 2))
        $checkBoxes[$mod.id] = $cb
        $idx++
    }
    $cardMods.Controls.Add($modsGrid)
    $mainLayout.Controls.Add($cardMods, 0, 1)

    # Row 2: BYO-DLL Dark DataGridView (zero white headers!)
    $cardDll = & $newCard 'BYO-DLL Status (Bring Your Own DLLs - Drop proprietary DLLs here to validate & import)'
    $cardDll.Dock = 'Fill'; $cardDll.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 6); $cardDll.AllowDrop = $true

    $dgv = New-Object System.Windows.Forms.DataGridView
    $dgv.Dock = 'Fill'
    $dgv.BackgroundColor = $cBgCtrl
    $dgv.BorderStyle = 'None'
    $dgv.GridColor = $cBorder
    $dgv.RowHeadersVisible = $false
    $dgv.AllowUserToAddRows = $false
    $dgv.AllowUserToDeleteRows = $false
    $dgv.AllowUserToResizeRows = $false
    $dgv.ReadOnly = $true
    $dgv.SelectionMode = 'FullRowSelect'
    $dgv.MultiSelect = $false
    $dgv.AutoSizeColumnsMode = 'Fill'
    $dgv.EnableHeadersVisualStyles = $false
    $dgv.ColumnHeadersBorderStyle = 'Single'
    $dgv.ColumnHeadersHeight = 28
    $dgv.ColumnHeadersHeightSizeMode = 'DisableResizing'
    $dgv.ColumnHeadersDefaultCellStyle.BackColor = [System.Drawing.Color]::FromArgb(26, 26, 26)
    $dgv.ColumnHeadersDefaultCellStyle.ForeColor = [System.Drawing.Color]::FromArgb(200, 200, 200)
    $dgv.ColumnHeadersDefaultCellStyle.Font = $fSec
    $dgv.DefaultCellStyle.BackColor = $cBgCtrl
    $dgv.DefaultCellStyle.ForeColor = $cFgMain
    $dgv.DefaultCellStyle.SelectionBackColor = [System.Drawing.Color]::FromArgb(52, 52, 52)
    $dgv.DefaultCellStyle.SelectionForeColor = $cFgMain
    $dgv.AlternatingRowsDefaultCellStyle.BackColor = [System.Drawing.Color]::FromArgb(38, 38, 38)
    $dgv.AllowDrop = $true

    $col1 = New-Object System.Windows.Forms.DataGridViewTextBoxColumn; $col1.HeaderText = 'DLL'; $col1.FillWeight = 28
    $col2 = New-Object System.Windows.Forms.DataGridViewTextBoxColumn; $col2.HeaderText = 'Status'; $col2.FillWeight = 13
    $col3 = New-Object System.Windows.Forms.DataGridViewTextBoxColumn; $col3.HeaderText = 'Target Path'; $col3.FillWeight = 29
    $col4 = New-Object System.Windows.Forms.DataGridViewTextBoxColumn; $col4.HeaderText = 'Version / Source'; $col4.FillWeight = 30
    [void]$dgv.Columns.Add($col1)
    [void]$dgv.Columns.Add($col2)
    [void]$dgv.Columns.Add($col3)
    [void]$dgv.Columns.Add($col4)
    $cardDll.Controls.Add($dgv)
    $mainLayout.Controls.Add($cardDll, 0, 2)

    # Row 3: Log
    $cardLog = & $newCard 'Activity Log'
    $cardLog.Dock = 'Fill'; $cardLog.Margin = New-Object System.Windows.Forms.Padding(0, 0, 0, 6)
    $txtLog = New-Object System.Windows.Forms.TextBox
    $txtLog.Multiline = $true; $txtLog.ReadOnly = $true; $txtLog.ScrollBars = 'Vertical'; $txtLog.Dock = 'Fill'
    $txtLog.BackColor = $cBgCtrl; $txtLog.ForeColor = $cFgMuted; $txtLog.Font = $fMono; $txtLog.BorderStyle = 'None'
    $cardLog.Controls.Add($txtLog)
    $mainLayout.Controls.Add($cardLog, 0, 3)

    # Row 4: Action & Play Bar
    $barPanel = New-Object System.Windows.Forms.Panel
    $barPanel.Dock = 'Fill'; $barPanel.BackColor = $cBgWin; $barPanel.Padding = New-Object System.Windows.Forms.Padding(0, 6, 0, 0)
    $mainLayout.Controls.Add($barPanel, 0, 4)

    $leftActions = New-Object System.Windows.Forms.FlowLayoutPanel
    $leftActions.Dock = 'Left'; $leftActions.AutoSize = $true; $leftActions.WrapContents = $false
    $btnScan    = & $newFlatBtn 'Scan DLLs' 102 32 $false
    $btnImport  = & $newFlatBtn 'Import DLL...' 108 32 $false
    $btnUpdate  = & $newFlatBtn 'Update' 88 32 $false
    $btnInstall = & $newFlatBtn 'Install / Apply' 124 32 $false
    foreach ($b in @($btnScan, $btnImport, $btnUpdate, $btnInstall)) { $b.Margin = New-Object System.Windows.Forms.Padding(0, 2, 6, 0) }
    $leftActions.Controls.AddRange(@($btnScan, $btnImport, $btnUpdate, $btnInstall))
    $barPanel.Controls.Add($leftActions)

    $rightPlay = New-Object System.Windows.Forms.FlowLayoutPanel
    $rightPlay.Dock = 'Right'; $rightPlay.AutoSize = $true; $rightPlay.WrapContents = $false
    $cmbPlayRes = & $newDarkCombo @('1920x1080', '2560x1440') 102
    $cmbPlayRes.Margin = New-Object System.Windows.Forms.Padding(0, 5, 6, 0)
    & $setComboVal $cmbPlayRes $PresetRes

    $cmbProfile = & $newDarkCombo @('Series X', 'Series S') 90
    $cmbProfile.Margin = New-Object System.Windows.Forms.Padding(0, 5, 6, 0)
    $cmbProfile.SelectedIndex = 0

    $chkPlayPunk = New-Object System.Windows.Forms.CheckBox
    $chkPlayPunk.Text = 'PUNKSCALER'; $chkPlayPunk.Checked = $true; $chkPlayPunk.AutoSize = $true; $chkPlayPunk.ForeColor = $cFgMain; $chkPlayPunk.Margin = New-Object System.Windows.Forms.Padding(2, 9, 8, 0)

    $btnPlay = & $newFlatBtn 'PLAY' 106 32 $true
    $btnPlay.Margin = New-Object System.Windows.Forms.Padding(0, 2, 0, 0)
    $rightPlay.Controls.AddRange(@($cmbPlayRes, $cmbProfile, $chkPlayPunk, $btnPlay))
    $barPanel.Controls.Add($rightPlay)

    # ==================== TAB 2: F10 / settings.ini ====================
    $f10Outer = New-Object System.Windows.Forms.TableLayoutPanel
    $f10Outer.Dock = 'Fill'; $f10Outer.ColumnCount = 1; $f10Outer.RowCount = 2
    [void]$f10Outer.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 100)))
    [void]$f10Outer.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 48)))
    $pageF10.Controls.Add($f10Outer)

    $cardF10 = & $newCard 'LarperZ3n F10 Configuration (data\7952987A\settings.ini)'
    $cardF10.Dock = 'Fill'
    $f10Scroll = New-Object System.Windows.Forms.Panel; $f10Scroll.Dock = 'Fill'; $f10Scroll.AutoScroll = $true; $f10Scroll.BackColor = $cBgCard
    $f10Grid = New-Object System.Windows.Forms.TableLayoutPanel
    $f10Grid.Dock = 'Top'; $f10Grid.AutoSize = $true; $f10Grid.ColumnCount = 4; $f10Grid.BackColor = $cBgCard
    [void]$f10Grid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 210)))
    [void]$f10Grid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
    [void]$f10Grid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 210)))
    [void]$f10Grid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))

    $f10Fields = @(
        @{ Sec='picture';  Key='resolution';                  Label='Resolution';             Opts=@('1920x1080','2560x1440','3840x2160') }
        @{ Sec='picture';  Key='upscaler';                    Label='Upscaler';               Opts=@('dlss-rr','fsr','dlss','xess','taa','off') }
        @{ Sec='picture';  Key='upscaler_mode';               Label='Upscaler Mode';          Opts=@('ultra quality','quality','balanced','performance','native') }
        @{ Sec='picture';  Key='upscaler_sharpening';         Label='Sharpening';             Opts=@('off','on','default') }
        @{ Sec='picture';  Key='frame_generation';            Label='Frame Gen (F10)';        Opts=@('off','on','default') }
        @{ Sec='picture';  Key='sync_interval';               Label='V-Sync Interval';        Opts=@('0','1','2') }
        @{ Sec='picture';  Key='borderless';                  Label='Borderless';             Opts=@('on','off') }
        @{ Sec='picture';  Key='antilag2';                    Label='Anti-Lag 2';             Opts=@('off','on','default') }
        @{ Sec='picture';  Key='reflex';                      Label='Reflex';                 Opts=@('off','on','default') }
        @{ Sec='untested'; Key='desired_fps';                 Label='Desired FPS';            Opts=@('30','40','60','default') }
        @{ Sec='untested'; Key='global_illumination_quality'; Label='Global Illumination';    Opts=@('low','medium','high','ultra','default') }
        @{ Sec='untested'; Key='reflection_quality';          Label='Reflections';            Opts=@('low','medium','high','ultra','default') }
        @{ Sec='untested'; Key='local_shadow_quality';        Label='Local Shadows';          Opts=@('low','medium','high','ultra','default') }
        @{ Sec='untested'; Key='mirror_quality';              Label='Mirror Quality';         Opts=@('low','medium','high','ultra','default') }
        @{ Sec='untested'; Key='bvh_quality';                 Label='BVH Quality';            Opts=@('low','medium','high','default') }
        @{ Sec='untested'; Key='rt_local_shadows';            Label='RT Local Shadows';       Opts=@('off','low','medium','high','default') }
        @{ Sec='untested'; Key='rt_directional_shadows';      Label='RT Directional Shadows'; Opts=@('off','low','medium','high','default') }
        @{ Sec='untested'; Key='rt_dynamic_shadows';          Label='RT Dynamic Shadows';     Opts=@('off','on','default') }
        @{ Sec='untested'; Key='lod_scale';                   Label='LOD Scale';              Opts=@('0.5','0.75','1.0','default') }
        @{ Sec='untested'; Key='grass_lod';                   Label='Grass LOD';              Opts=@('0.25','0.5','0.75','1.0','default') }
    )
    $f10Controls = @{}
    for ($i = 0; $i -lt $f10Fields.Count; $i++) {
        $fd = $f10Fields[$i]
        $colBase = ($i % 2) * 2
        $row = [math]::Floor($i / 2)
        $l = New-Object System.Windows.Forms.Label
        $l.Text = $fd.Label; $l.Dock = 'Fill'; $l.Height = 30; $l.TextAlign = 'MiddleLeft'; $l.ForeColor = [System.Drawing.Color]::FromArgb(212, 212, 212)
        $c = & $newDarkCombo $fd.Opts 0
        $c.Margin = New-Object System.Windows.Forms.Padding(0, 4, 18, 4)
        $f10Grid.Controls.Add($l, $colBase, $row)
        $f10Grid.Controls.Add($c, $colBase + 1, $row)
        $f10Controls["$($fd.Sec).$($fd.Key)"] = @{ Spec = $fd; Ctrl = $c }
    }
    $f10Scroll.Controls.Add($f10Grid); $cardF10.Controls.Add($f10Scroll); $f10Outer.Controls.Add($cardF10, 0, 0)

    $f10Bar = New-Object System.Windows.Forms.FlowLayoutPanel; $f10Bar.Dock = 'Fill'; $f10Bar.Padding = New-Object System.Windows.Forms.Padding(0, 8, 0, 0)
    $btnF10Load   = & $newFlatBtn 'Cargar settings.ini' 150 32 $false
    $btnF10Preset = & $newFlatBtn 'Preset RDNA 4' 135 32 $false
    $btnF10Save   = & $newFlatBtn 'Guardar settings.ini' 165 32 $true
    foreach ($b in @($btnF10Load, $btnF10Preset, $btnF10Save)) { $b.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 0) }
    $f10Bar.Controls.AddRange(@($btnF10Load, $btnF10Preset, $btnF10Save))
    $f10Outer.Controls.Add($f10Bar, 0, 1)

    # ==================== TAB 3: PUNKSCALER / OptiScaler.ini ====================
    $optiOuter = New-Object System.Windows.Forms.TableLayoutPanel
    $optiOuter.Dock = 'Fill'; $optiOuter.ColumnCount = 1; $optiOuter.RowCount = 2
    [void]$optiOuter.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Percent, 100)))
    [void]$optiOuter.RowStyles.Add((New-Object System.Windows.Forms.RowStyle([System.Windows.Forms.SizeType]::Absolute, 48)))
    $pageOpti.Controls.Add($optiOuter)

    $cardOpti = & $newCard 'PUNKSCALER Configuration (bin\OptiScaler.ini - External Decoupled Plugin)'
    $cardOpti.Dock = 'Fill'
    $optiScroll = New-Object System.Windows.Forms.Panel; $optiScroll.Dock = 'Fill'; $optiScroll.AutoScroll = $true; $optiScroll.BackColor = $cBgCard
    $optiGrid = New-Object System.Windows.Forms.TableLayoutPanel
    $optiGrid.Dock = 'Top'; $optiGrid.AutoSize = $true; $optiGrid.ColumnCount = 4; $optiGrid.BackColor = $cBgCard
    [void]$optiGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 225)))
    [void]$optiGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))
    [void]$optiGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Absolute, 225)))
    [void]$optiGrid.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle([System.Windows.Forms.SizeType]::Percent, 50)))

    $optiFields = @(
        @{ Sec='Spoofing';  Key='Dxgi';                   Label='DXGI Spoofing';           Opts=@('false','true','auto') }
        @{ Sec='Upscalers'; Key='Dx12Upscaler';           Label='DX12 Upscaler';           Opts=@('ffx','xess','dlss','auto') }
        @{ Sec='OpenRR';    Key='RrBackend';              Label='Ray Reconstruction';      Opts=@('openrr','off','auto') }
        @{ Sec='OpenRR';    Key='Fp8';                    Label='OpenRR FP8 (RDNA 4)';     Opts=@('true','false','auto') }
        @{ Sec='OpenRR';    Key='NrBackend';              Label='Neural Render Backend';   Opts=@('off','auto') }
        @{ Sec='OpenRR';    Key='AmdGraphicsWait';        Label='AMD Graphics Wait';       Opts=@('0','1','auto') }
        @{ Sec='Mochizuki'; Key='MochizukiRenoIntensity'; Label='Mochizuki Reno Intensity';Opts=@('auto','0.0','0.5','1.0') }
        @{ Sec='Mochizuki'; Key='MochizukiRenoLocalTone'; Label='Mochizuki Local Tone';    Opts=@('auto','0.0','0.5','1.0') }
        @{ Sec='FrameGen';  Key='Enabled';                Label='Frame Gen Enabled';       Opts=@('true','false','auto') }
        @{ Sec='FrameGen';  Key='FGInput';                Label='FG Input';                Opts=@('Upscaler','DLSSG','FSRFG','XeFG','auto') }
        @{ Sec='FrameGen';  Key='FGOutput';               Label='FG Output';               Opts=@('FlipMeter','XeFG','FSRFG','OpenFG','auto') }
        @{ Sec='FrameGen';  Key='FGNvngxReplacement';     Label='NVNGX FG Provider';       Opts=@('DLSSG-XeFG','FFX','Nukem9','OpenFG','auto') }
        @{ Sec='FlipMeter'; Key='InterpolationCount';     Label='FlipMeter Interp Count';  Opts=@('1','2','3') }
        @{ Sec='FlipMeter'; Key='TargetFps';              Label='FlipMeter Target FPS';    Opts=@('auto','60','99.6','120','144') }
    )
    $optiControls = @{}
    for ($i = 0; $i -lt $optiFields.Count; $i++) {
        $fd = $optiFields[$i]
        $colBase = ($i % 2) * 2
        $row = [math]::Floor($i / 2)
        $l = New-Object System.Windows.Forms.Label
        $l.Text = $fd.Label; $l.Dock = 'Fill'; $l.Height = 30; $l.TextAlign = 'MiddleLeft'; $l.ForeColor = [System.Drawing.Color]::FromArgb(212, 212, 212)
        $c = & $newDarkCombo $fd.Opts 0
        $c.Margin = New-Object System.Windows.Forms.Padding(0, 4, 18, 4)
        $optiGrid.Controls.Add($l, $colBase, $row)
        $optiGrid.Controls.Add($c, $colBase + 1, $row)
        $optiControls["$($fd.Sec).$($fd.Key)"] = @{ Spec = $fd; Ctrl = $c }
    }
    $optiScroll.Controls.Add($optiGrid); $cardOpti.Controls.Add($optiScroll); $optiOuter.Controls.Add($cardOpti, 0, 0)

    $optiBar = New-Object System.Windows.Forms.FlowLayoutPanel; $optiBar.Dock = 'Fill'; $optiBar.Padding = New-Object System.Windows.Forms.Padding(0, 8, 0, 0)
    $btnOptiLoad   = & $newFlatBtn 'Cargar OptiScaler.ini' 165 32 $false
    $btnOptiPreset = & $newFlatBtn 'Preset RDNA 4' 135 32 $false
    $btnOptiSave   = & $newFlatBtn 'Guardar OptiScaler.ini' 175 32 $true
    foreach ($b in @($btnOptiLoad, $btnOptiPreset, $btnOptiSave)) { $b.Margin = New-Object System.Windows.Forms.Padding(0, 0, 8, 0) }
    $optiBar.Controls.AddRange(@($btnOptiLoad, $btnOptiPreset, $btnOptiSave))
    $optiOuter.Controls.Add($optiBar, 0, 1)

    # ==================== EVENT HANDLERS ====================
    $appendLog = {
        param([string]$msg)
        $txtLog.AppendText("[$(Get-Date -Format 'HH:mm:ss')] $msg`r`n")
        [System.Windows.Forms.Application]::DoEvents()
    }
    $getSelectedMods = {
        $list = @()
        foreach ($k in $checkBoxes.Keys) { if ($checkBoxes[$k].Checked) { $list += $k } }
        return $list
    }
    $refreshDllGrid = {
        param($items)
        $dgv.Rows.Clear()
        foreach ($it in $items) {
            $detail = if ($it.Status -eq 'Installed') {
                if ($it.InstalledVer) { "v$($it.InstalledVer)" } else { 'Installed (OK)' }
            } elseif ($it.BestCandidate) {
                $v = if ($it.BestCandidate.Version) { "v$($it.BestCandidate.Version) - " } else { '' }
                "$v$($it.BestCandidate.Path)"
            } else { 'Drop .dll here or use Import DLL' }
            [void]$dgv.Rows.Add($it.FileName, $it.Status, $it.TargetRelPath, $detail)
        }
    }

    $loadF10FromDisk = {
        $p = Join-Path $txtInst.Text 'data\7952987A\settings.ini'
        $ini = Read-IniFile -Path $p
        foreach ($k in $f10Controls.Keys) {
            $e = $f10Controls[$k]
            $secObj = $ini[$e.Spec.Sec]
            if ($secObj -and $secObj.Contains($e.Spec.Key)) { & $setComboVal $e.Ctrl ([string]$secObj[$e.Spec.Key]) }
            else { & $setComboVal $e.Ctrl '' }
        }
        & $appendLog "Loaded F10 settings from $p"
    }
    $loadOptiFromDisk = {
        $p = Join-Path $txtInst.Text 'bin\OptiScaler.ini'
        $ini = Read-IniFile -Path $p
        foreach ($k in $optiControls.Keys) {
            $e = $optiControls[$k]
            $secObj = $ini[$e.Spec.Sec]
            if ($secObj -and $secObj.Contains($e.Spec.Key)) { & $setComboVal $e.Ctrl ([string]$secObj[$e.Spec.Key]) }
            else { & $setComboVal $e.Ctrl '' }
        }
        & $appendLog "Loaded PUNKSCALER config from $p"
    }

    $btnTabMain.Add_Click({ & $switchTab 'main' })
    $btnTabF10.Add_Click({ & $loadF10FromDisk; & $switchTab 'f10' })
    $btnTabOpti.Add_Click({ & $loadOptiFromDisk; & $switchTab 'opti' })

    $btnF10Load.Add_Click({ & $loadF10FromDisk })
    $btnF10Preset.Add_Click({
        Write-SafeSettingsPreset -TargetInstallDir $txtInst.Text -Resolution $cmbPlayRes.Text -UseOpenRR $checkBoxes['openrr_fp8'].Checked -ForceOverwrite -Log $appendLog
        & $loadF10FromDisk
    })
    $btnF10Save.Add_Click({
        $p = Join-Path $txtInst.Text 'data\7952987A\settings.ini'
        $upd = @{}
        foreach ($k in $f10Controls.Keys) {
            $e = $f10Controls[$k]
            if (-not [string]::IsNullOrWhiteSpace($e.Ctrl.Text)) {
                if (-not $upd.ContainsKey($e.Spec.Sec)) { $upd[$e.Spec.Sec] = @{} }
                $upd[$e.Spec.Sec][$e.Spec.Key] = $e.Ctrl.Text.Trim()
            }
        }
        Set-IniValuesPreserving -Path $p -Updates $upd
        & $appendLog "Saved F10 settings -> $p"
        [System.Windows.Forms.MessageBox]::Show("Guardado en:`n$p", 'F10 / settings.ini', 'OK', 'Information') | Out-Null
    })

    $btnOptiLoad.Add_Click({ & $loadOptiFromDisk })
    $btnOptiPreset.Add_Click({
        Write-SafeOptiScalerPreset -TargetInstallDir $txtInst.Text -EnableDlssgXeFg $checkBoxes['dlssg_xefg'].Checked -Log $appendLog
        & $loadOptiFromDisk
    })
    $btnOptiSave.Add_Click({
        $p = Join-Path $txtInst.Text 'bin\OptiScaler.ini'
        $upd = @{}
        foreach ($k in $optiControls.Keys) {
            $e = $optiControls[$k]
            if (-not [string]::IsNullOrWhiteSpace($e.Ctrl.Text)) {
                if (-not $upd.ContainsKey($e.Spec.Sec)) { $upd[$e.Spec.Sec] = @{} }
                $upd[$e.Spec.Sec][$e.Spec.Key] = $e.Ctrl.Text.Trim()
            }
        }
        Set-IniValuesPreserving -Path $p -Updates $upd
        & $appendLog "Saved OptiScaler.ini -> $p"
        [System.Windows.Forms.MessageBox]::Show("Guardado en:`n$p", 'PUNKSCALER / OptiScaler.ini', 'OK', 'Information') | Out-Null
    })

    $onDragEnter = { param($s, $e) if ($e.Data.GetDataPresent([Windows.Forms.DataFormats]::FileDrop)) { $e.Effect = 'Copy' } }
    $onDrop = {
        param($s, $e)
        if ($e.Data.GetDataPresent([Windows.Forms.DataFormats]::FileDrop)) {
            foreach ($f in $e.Data.GetData([Windows.Forms.DataFormats]::FileDrop)) {
                try { Import-ByoDllFile -SourcePath $f -TargetInstallDir $txtInst.Text -Log $appendLog | Out-Null }
                catch { & $appendLog "Import error: $($_.Exception.Message)" }
            }
            $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
            & $refreshDllGrid $res
        }
    }
    $cardDll.Add_DragEnter($onDragEnter); $cardDll.Add_DragDrop($onDrop)
    $dgv.Add_DragEnter($onDragEnter); $dgv.Add_DragDrop($onDrop)

    $btnScan.Add_Click({
        $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
        & $refreshDllGrid $res
    })
    $btnImport.Add_Click({
        $ofd = New-Object System.Windows.Forms.OpenFileDialog; $ofd.Filter = 'DLL files (*.dll)|*.dll'; $ofd.Multiselect = $true
        if ($ofd.ShowDialog() -eq 'OK') {
            foreach ($f in $ofd.FileNames) {
                try { Import-ByoDllFile -SourcePath $f -TargetInstallDir $txtInst.Text -Log $appendLog | Out-Null }
                catch { & $appendLog "Import error: $($_.Exception.Message)" }
            }
            $res = Find-LocalByoDlls -TargetInstallDir $txtInst.Text -SelectedModules (& $getSelectedMods) -Log $appendLog
            & $refreshDllGrid $res
        }
    })
    $btnUpdate.Add_Click({
        try {
            $res = Invoke-InstallOrUpdate -TargetInstallDir $txtInst.Text -TargetGameDir $txtGame.Text -ArchChoice $CpuArch -Resolution $cmbPlayRes.Text -SelectedModules (& $getSelectedMods) -IsUpdateOnly $true -AutoCopyFoundDlls $false -Log $appendLog
            & $refreshDllGrid $res
            & $appendLog 'Update check completed.'
        } catch { & $appendLog "ERROR: $($_.Exception.Message)" }
    })
    $btnInstall.Add_Click({
        try {
            $res = Invoke-InstallOrUpdate -TargetInstallDir $txtInst.Text -TargetGameDir $txtGame.Text -ArchChoice $CpuArch -Resolution $cmbPlayRes.Text -SelectedModules (& $getSelectedMods) -IsUpdateOnly $false -AutoCopyFoundDlls $true -Log $appendLog
            & $refreshDllGrid $res
            & $appendLog 'Install / Apply completed.'
        } catch { & $appendLog "ERROR: $($_.Exception.Message)" }
    })
    $btnPlay.Add_Click({
        $launcher = Join-Path $txtInst.Text 'bin\launch-larperzen.ps1'
        $exe = Join-Path $txtInst.Text 'bin\larperzen.exe'
        if (-not (Test-Path -LiteralPath $exe)) {
            [System.Windows.Forms.MessageBox]::Show("No se encontro bin\larperzen.exe en:`n$($txtInst.Text)`n`nEjecuta Install / Apply o apunta Install Folder a tu carpeta de LarperZ3n.", 'Play', 'OK', 'Warning') | Out-Null
            return
        }
        if (-not (Test-Path -LiteralPath $launcher)) { Write-CleanLaunchers -TargetInstallDir $txtInst.Text -Log $appendLog }
        $playArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $launcher, '-Res', $cmbPlayRes.Text)
        if ($cmbProfile.Text -eq 'Series S') { $playArgs += '-SeriesS' }
        if (-not $chkPlayPunk.Checked) { $playArgs += '-NoPunkScaler' }
        & $appendLog "Launching LarperZ3n ($($cmbProfile.Text), $($cmbPlayRes.Text), PUNKSCALER=$($chkPlayPunk.Checked))..."
        Start-Process -FilePath 'powershell.exe' -ArgumentList $playArgs -WorkingDirectory $txtInst.Text
    })

    & $switchTab 'main'
    & $appendLog "LarperZ3n Launcher ready. Hardware: $($hw.CpuName) ($($hw.RecommendedArch)) / $($hw.GpuName) [$($hw.GpuTier)]."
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
        $lz = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.larperzen.releasesLatestApi
        $pk = Get-LatestGitHubRelease -ApiUrl $Manifest.repos.punkscaler.releasesLatestApi
        Write-Host ("LarperZ3n latest : " + $(if ($lz.Available) { $lz.TagName } else { "none ($($lz.Error))" }))
        Write-Host ("PUNKSCALER latest: " + $(if ($pk.Available) { $pk.TagName } else { "none ($($pk.Error))" }))
    }
    if ($ScanOnly) {
        $scan = Find-LocalByoDlls -TargetInstallDir $InstallDir -SelectedModules $defaultMods -ExtraPaths $ExtraScanPaths
        $scan | Select-Object FileName, Status, TargetRelPath, InstalledVer | Format-Table -AutoSize
    }
    exit 0
}
if ($DevMode) {
    Write-Host "Developer Mode: git clone $($Manifest.repos.larperzen.repoUrl).git"
    exit 0
}
if ($Unattended -or $Update) {
    $scan = Invoke-InstallOrUpdate -TargetInstallDir $InstallDir -TargetGameDir $GameDir -ArchChoice $CpuArch -Resolution $PresetRes -SelectedModules $defaultMods -IsUpdateOnly ([bool]$Update) -AutoCopyFoundDlls (-not $Update) -ExtraPaths $ExtraScanPaths
    $scan | Select-Object FileName, Status, TargetRelPath | Format-Table -AutoSize
    exit 0
}

Show-SetupGui
#endregion
