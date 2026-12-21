<#
  Build exactly the same processed graph and partition store as the Mac, so the Windows
  worker can read its partitions locally (no 1 GB transfer over Wi-Fi).
      .\scripts\windows\prepare_data.ps1 -Dataset orkut -P 8 -Partitioner ldg
  The store fingerprint is checked at run time; a mismatch stops the job with a clear error.
#>
param([string]$Dataset = "orkut", [int]$P = 8, [string]$Partitioner = "ldg")
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$py = ".\.venv\Scripts\python.exe"
& $py -m bd34 download   --dataset $Dataset
& $py -m bd34 preprocess --dataset $Dataset --engine local
& $py -m bd34 partition  --dataset $Dataset --P $P --partitioner $Partitioner
Get-Content "data\stores\${Dataset}_${Partitioner}_P${P}\store.json" | Select-String fingerprint
