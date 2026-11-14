# Laptop (Windows PowerShell, OpenSSH client): expose the SDM policy server (127.0.0.1:8100 inside the pod)
# on 0.0.0.0:8100 of this laptop so the RB-Y1 UPC can reach ws://<laptop IP>:8100.
# ASCII only on purpose: Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI and breaks on Korean text.
#
# usage:  powershell -ExecutionPolicy Bypass -File tunnel.ps1 -SshHost <SDM ssh Host from ~/.ssh/config> [-Port 8100]
# firewall (admin PowerShell, once):
#   New-NetFirewallRule -DisplayName "pi05-8100" -Direction Inbound -LocalPort 8100 -Protocol TCP -Action Allow
param(
  [Parameter(Mandatory = $true)][string]$SshHost,
  [int]$Port = 8100
)
Write-Host "Addresses of this laptop (give the robot-LAN one to the UPC):"
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -ne "127.0.0.1" } |
  ForEach-Object { Write-Host ("  {0}  ({1})" -f $_.IPAddress, $_.InterfaceAlias) }
while ($true) {
  Write-Host ("{0} ssh -L 0.0.0.0:{1} -> {2}:127.0.0.1:{1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Port, $SshHost)
  ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes `
      -L "0.0.0.0:${Port}:127.0.0.1:${Port}" $SshHost
  Write-Host ("{0} tunnel closed, retry in 5 s" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
  Start-Sleep -Seconds 5
}
