# PowerShell 7. CAMUS, Leclerc et al. (2019), DOI 10.1109/TMI.2019.2900516.
# Public mirror, CC BY-NC-SA 4.0, non-commercial scientific research.
param([ValidateRange(1,500)][int]$Count=94, [ValidateRange(1,10)][int]$Parallel=6)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'datasets/camus'
$revision = '488258e999a75b6a8dc4bc7b24f3d271a6fd758b'
$base = "https://huggingface.co/datasets/miyuki17/CAMUS_public/resolve/$revision"
New-Item -ItemType Directory -Path $root -Force | Out-Null
$license = Join-Path $root 'LICENSE_TERMS.md'
if (-not (Test-Path -LiteralPath $license)) {
    Invoke-WebRequest -Uri "$base/LICENSE_TERMS.md" -UseBasicParsing -OutFile $license -TimeoutSec 60 -MaximumRetryCount 2
}
$files = 1..$Count | ForEach-Object -Parallel {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    $name = 'patient{0:0000}' -f $_
    $dest = Join-Path $using:root $name
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    foreach ($file in @('Info_4CH.cfg', "$($name)_4CH_half_sequence_gt.nii.gz","$($name)_4CH_half_sequence.nii.gz")){
        $path = Join-Path $dest $file
        $uri = "$using:base/database_nifti/$name/$file"
        if (-not (Test-Path -LiteralPath $path)) {
            for ($try=1; $try -le 4; $try++) {
                try {
                    Invoke-WebRequest -Uri $uri -UseBasicParsing -OutFile "$path.part" -TimeoutSec 100
                    if ($file.EndsWith('.gz')) {
                        $stream = [IO.File]::OpenRead("$path.part")
                        try {
                            $gz = [IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
                            try { $gz.CopyTo([IO.Stream]::Null) } finally { $gz.Dispose() }
                        } finally { $stream.Dispose() }
                    } elseif (-not (Select-String -LiteralPath "$path.part" -Pattern '^ED:' -Quiet)) {
                        throw 'Invalid CAMUS configuration'
                    }
                    Move-Item -LiteralPath "$path.part" -Destination $path
                    break
                } catch {
                    if ($try -eq 4) { throw }
                    Start-Sleep -Seconds (2*$try)
                }
            }
        }
        [pscustomobject]@{file="$name/$file"; bytes=(Get-Item -LiteralPath $path).Length
            sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower(); url=$uri}
    }
    Write-Host $name
} -ThrottleLimit $Parallel
if ($files.Count -ne 3*$Count) { throw "Incomplete download, rerun to resume from saved files." }
$files | Sort-Object file | Export-Csv -LiteralPath (Join-Path $root "manifest_$Count.csv") -NoTypeInformation -Encoding utf8
