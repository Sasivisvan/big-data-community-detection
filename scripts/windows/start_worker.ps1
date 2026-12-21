<#
  Join the Mac's Spark master as a worker.
      .\scripts\windows\start_worker.ps1 -Master spark://192.168.1.10:7077 -MyIp 192.168.1.11 -Cores 4 -Memory 4g
  Keep this window open while the job runs. Allow "OpenJDK Platform binary" through
  Windows Defender Firewall (Private networks) when prompted.
#>
param([Parameter(Mandatory = $true)][string]$Master, [Parameter(Mandatory = $true)][string]$MyIp,
      [int]$Cores = 4, [string]$Memory = "4g")
$ErrorActionPreference = "Stop"
$repo = Resolve-Path "$PSScriptRoot\..\.."
. "$repo\.venv\Scripts\Activate.ps1"            # executors run `python` from this venv
$env:BD34_STORE_ROOT = "$repo\data\stores"        # partitions are read from the local copy
$env:SPARK_LOCAL_IP = $MyIp
$env:SPARK_PUBLIC_DNS = $MyIp
$env:HADOOP_HOME = "$env:USERPROFILE\hadoop"
$env:PATH = "$env:HADOOP_HOME\bin;$env:PATH"
$env:PYSPARK_PYTHON = "python"
& "$env:SPARK_HOME\bin\spark-class.cmd" org.apache.spark.deploy.worker.Worker $Master `
    --host $MyIp --cores $Cores --memory $Memory --port 40100 --webui-port 8081
