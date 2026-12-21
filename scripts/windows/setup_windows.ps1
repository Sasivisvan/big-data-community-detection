<#
  BD-34 setup for a Windows laptop (worker in the two-machine Spark cluster, or standalone runs).
  Run in PowerShell from the repository root:
      Set-ExecutionPolicy -Scope Process Bypass
      .\scripts\windows\setup_windows.ps1
  Prerequisites (install once, e.g. with winget):
      winget install EclipseAdoptium.Temurin.17.JDK
      winget install Python.Python.3.12
      winget install Git.Git
  Spark 4.3.0 must be unpacked and SPARK_HOME set (this script can do it with -InstallSpark).
#>
param([switch]$InstallSpark, [string]$SparkDir = "$env:USERPROFILE\spark")
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

function Need($cmd, $hint) { if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found. $hint" } }
Need java "Install Java 17: winget install EclipseAdoptium.Temurin.17.JDK (then reopen PowerShell)"
Need py   "Install Python 3.12: winget install Python.Python.3.12"

# ---- Spark 4.3.0 (same version as the Mac)
if ($InstallSpark -and -not (Test-Path "$SparkDir\bin\spark-class.cmd")) {
    $tgz = "$env:TEMP\spark-4.3.0-bin-hadoop3.tgz"
    Write-Host "Downloading Spark 4.3.0 (~560 MB)..."
    curl.exe -L -o $tgz https://archive.apache.org/dist/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz
    New-Item -ItemType Directory -Force -Path $SparkDir | Out-Null
    tar -xzf $tgz -C $SparkDir --strip-components=1
    [Environment]::SetEnvironmentVariable("SPARK_HOME", $SparkDir, "User")
    $env:SPARK_HOME = $SparkDir
}
if (-not $env:SPARK_HOME) { throw "Set SPARK_HOME (or rerun with -InstallSpark)" }

# ---- winutils.exe + hadoop.dll (Hadoop's local file system on Windows needs them)
$hadoop = "$env:USERPROFILE\hadoop"
if (-not (Test-Path "$hadoop\bin\winutils.exe")) {
    New-Item -ItemType Directory -Force -Path "$hadoop\bin" | Out-Null
    $base = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.6/bin"
    curl.exe -L -o "$hadoop\bin\winutils.exe" "$base/winutils.exe"
    curl.exe -L -o "$hadoop\bin\hadoop.dll"   "$base/hadoop.dll"
}
[Environment]::SetEnvironmentVariable("HADOOP_HOME", $hadoop, "User")
$env:HADOOP_HOME = $hadoop
$env:PATH = "$hadoop\bin;$env:PATH"

# ---- Python 3.12 virtualenv with this package
if (-not (Test-Path ".venv\Scripts\python.exe")) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$site = .\.venv\Scripts\python.exe -c "import site; print(site.getsitepackages()[-1])"
$py4j = (Get-ChildItem "$env:SPARK_HOME\python\lib\py4j-*-src.zip")[0].FullName
Set-Content -Path "$site\spark_home.pth" -Value "$env:SPARK_HOME\python`n$py4j"
.\.venv\Scripts\python.exe -c "import pyspark, numba; print('pyspark', pyspark.__version__, '| numba', numba.__version__)"
Write-Host "OK. Activate with: .\.venv\Scripts\Activate.ps1"
