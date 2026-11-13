# 노트북 (Windows PowerShell, OpenSSH client): SDM policy server 127.0.0.1:8100 을 노트북 0.0.0.0:8100 으로 연다.
# usage:  powershell -ExecutionPolicy Bypass -File tunnel.ps1 -SshHost <SDM ssh host> [-Port 8100]
# 방화벽은 관리자 PowerShell 에서 한 번:
#   New-NetFirewallRule -DisplayName "pi05-8100" -Direction Inbound -LocalPort 8100 -Protocol TCP -Action Allow
param(
  [Parameter(Mandatory = $true)][string]$SshHost,
  [int]$Port = 8100
)
Write-Host "UPC 에서 쓸 주소 (로봇 LAN 쪽을 고른다):"
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -ne "127.0.0.1" } |
  ForEach-Object { Write-Host ("  {0}  ({1})" -f $_.IPAddress, $_.InterfaceAlias) }
while ($true) {
  Write-Host ("{0} ssh -L 0.0.0.0:{1} -> {2}:127.0.0.1:{1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Port, $SshHost)
  ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes `
      -L "0.0.0.0:${Port}:127.0.0.1:${Port}" $SshHost
  Write-Host ("{0} tunnel 끊김, 5 s 뒤 다시" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
  Start-Sleep -Seconds 5
}
