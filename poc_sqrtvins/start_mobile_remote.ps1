<#
Start the mobile sqrtVINS POC behind a Cloudflare quick tunnel.

Run from PowerShell:
  powershell -ExecutionPolicy Bypass -File .\poc_sqrtvins\start_mobile_remote.ps1
#>
param(
  [int]$Port = 8765,
  [string]$Token = '',
  [ValidateSet('hor','floor1','floor2','floor3','floor4','floor5')]
  [string]$Floor = 'floor5',
  [ValidateSet('webnav_floor5','poc_hor')]
  [string]$Profile = 'webnav_floor5'
)
$ErrorActionPreference='Stop'
$poc=Split-Path -Parent $MyInvocation.MyCommand.Path
$engine=Split-Path -Parent $poc
$python=Join-Path $engine '.venv\Scripts\python.exe'
$candidates=@()
$cmd=Get-Command cloudflared -ErrorAction SilentlyContinue
if($cmd){$candidates += $cmd.Source}
$candidates += "$env:ProgramFiles\cloudflared\cloudflared.exe"
$candidates += "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe"
$cloudflared=$candidates | Where-Object {Test-Path $_} | Select-Object -First 1
if(-not(Test-Path $python)){throw "venv python not found: $python"}
if(-not $cloudflared){throw "cloudflared not found. Install once with: winget install --id Cloudflare.cloudflared"}
if(-not $Token){$Token=[Guid]::NewGuid().ToString('N')}
if($Floor -eq 'hor' -and $Profile -eq 'webnav_floor5'){$Profile='poc_hor'}

function Stop-StalePocProcesses {
  # A previous terminal can leave the server alive after the tunnel window is
  # closed. Only reclaim a listener when its command line is this POC; never
  # stop an unrelated service that happens to use the requested port.
  $listeners=Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
  foreach($listener in $listeners){
    $owner=Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)" -ErrorAction SilentlyContinue
    if(-not $owner){continue}
    if([string]$owner.CommandLine -notmatch 'poc_sqrtvins\.web_server'){
      throw "Port $Port is already used by a non-sqrtVINS process (PID $($listener.OwningProcess)). Choose another -Port."
    }
    Stop-Process -Id $listener.OwningProcess -Force -ErrorAction SilentlyContinue
    Write-Host "[sqrtvins] stopped stale server PID=$($listener.OwningProcess)"
  }

  # Also remove stale quick tunnels forwarding this same POC port.
  $portText=[regex]::Escape([string]$Port)
  $staleTunnels=Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" -ErrorAction SilentlyContinue |
    Where-Object {[string]$_.CommandLine -match "127\.0\.0\.1:$portText"}
  foreach($stale in $staleTunnels){
    Stop-Process -Id $stale.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Host "[sqrtvins] stopped stale tunnel PID=$($stale.ProcessId)"
  }
  Start-Sleep -Milliseconds 500
}

Stop-StalePocProcesses
$env:MOBILE_HTTP='1';$env:MOBILE_TOKEN=$Token;$env:MOBILE_PORT="$Port";$env:MOBILE_PROFILE=$Profile;$env:MOBILE_FLOOR_ID=$Floor
$server=$null;$tunnel=$null
try{
  $server=Start-Process -FilePath $python -ArgumentList '-m','poc_sqrtvins.web_server' -WorkingDirectory $engine -WindowStyle Hidden -PassThru
  $deadline=(Get-Date).AddSeconds(30);$up=$false
  do{Start-Sleep -Milliseconds 500;$up=Test-NetConnection 127.0.0.1 -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue}while(-not $up -and (Get-Date)-lt $deadline)
  if(-not $up){throw "mobile server did not start on port $Port"}
  $log=Join-Path $env:TEMP "sqrtvins_cloudflared_$Port.log"
  $tunnel=Start-Process -FilePath $cloudflared -ArgumentList 'tunnel','--url',"http://127.0.0.1:$Port" -WindowStyle Hidden -PassThru -RedirectStandardError $log -RedirectStandardOutput "$log.out"
  $url=$null;$deadline=(Get-Date).AddSeconds(60)
  do{
    Start-Sleep -Seconds 1
    if(Test-Path $log){$m=Select-String $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches|Select-Object -First 1;if($m){$url=$m.Matches[0].Value}}
  }while(-not $url -and (Get-Date)-lt $deadline)
  if(-not $url){throw "Cloudflare tunnel URL not found. Check $log"}
  Write-Host ''
  Write-Host 'OPEN THIS HTTPS URL ON YOUR PHONE:' -ForegroundColor Green
  Write-Host "$url/?k=$Token" -ForegroundColor Yellow
  Write-Host ''
  Write-Host 'Keep this PowerShell window open while testing. Ctrl+C stops server+tunnel.' -ForegroundColor Cyan
  Wait-Process -Id $tunnel.Id
}finally{
  foreach($p in @($tunnel,$server)){if($p -and -not $p.HasExited){Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue}}
}
