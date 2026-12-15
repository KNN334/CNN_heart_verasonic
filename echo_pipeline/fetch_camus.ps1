# Download source images only, pinned public CAMUS mirror, non-commercial research.
param([Parameter(Mandatory=$true)][string]$Destination,
      [ValidateRange(10,500)][int]$Count=94)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$revision = '488258e999a75b6a8dc4bc7b24f3d271a6fd758b'
$base = "https://huggingface.co/datasets/miyuki17/CAMUS_public/resolve/$revision"
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
$license = Join-Path $Destination 'LICENSE_TERMS.md'
if (-not (Test-Path -LiteralPath $license)) {
    Invoke-WebRequest -Uri "$base/LICENSE_TERMS.md?download=true" -OutFile $license -TimeoutSec 60 -MaximumRetryCount 3 -RetryIntervalSec 20
}
foreach ($index in 1..$Count) {
    $patient = 'patient{0:0000}' -f $index
    $folder = Join-Path $Destination $patient
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    foreach ($view in @('2CH','4CH')) {
        $name = "$($patient)_$($view)_half_sequence.nii.gz"
        $file = Join-Path $folder $name
        if (-not (Test-Path -LiteralPath $file)) {
            $uri = "$base/database_nifti/$patient/$($name)?download=true"
            Invoke-WebRequest -Uri $uri -OutFile "$file.part" -TimeoutSec 120 -MaximumRetryCount 3 -RetryIntervalSec 20
            $stream = [IO.File]::OpenRead("$file.part")
            try {
                $gzip = [IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
                try { $gzip.CopyTo([IO.Stream]::Null) } finally { $gzip.Dispose() }
            } finally { $stream.Dispose() }
            Move-Item -LiteralPath "$file.part" -Destination $file
        }
    }
    Write-Output $patient
}
