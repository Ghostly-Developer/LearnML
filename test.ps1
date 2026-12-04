# Usage: powershell -File test.ps1 1        (module number 1-7, or "1,2,3" for several; default all)
#        powershell -File test.ps1 -files "m9a-harness,impl/i9a,simple/s9a"   (test only these files under js/)
param([string]$mod = "0,1,2,3,4b,5,6,7,8,9,11,12", [string]$files = "")
if ($files -and -not $PSBoundParameters.ContainsKey('mod')) { $mod = "" }
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Google\Chrome\Application\chrome.exe" }
$url = "file:///" + (Join-Path $PSScriptRoot "test.html").Replace('\','/') + "?mod=$mod&files=$files&needimpl=1"
$tmp = Join-Path $env:TEMP ("lml-prof-" + [guid]::NewGuid())
$html = & $edge --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp" --allow-file-access-from-files --virtual-time-budget=15000 --dump-dom $url 2>$null | Out-String
$m = [regex]::Match($html, '<pre id="out">(.*?)</pre>', 'Singleline')
if ($m.Success) { [System.Net.WebUtility]::HtmlDecode($m.Groups[1].Value) } else { "NO OUTPUT (page failed to run)"; $html.Substring(0, [Math]::Min(1500, $html.Length)) }
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
