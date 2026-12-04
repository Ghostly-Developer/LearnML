# Renders every page of every lesson through the real app, in both modes.
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Google\Chrome\Application\chrome.exe" }
foreach ($run in @(@("simple","0,1,2,3,4"), @("simple","5,6,7,8,9,11,12"), @("full","1,2"), @("full","3,4"), @("full","5,6,7,8"), @("full","9"), @("full","0,11,12"))) {
  $mode = $run[0]; $mods = $run[1]
  $tmp = Join-Path $env:TEMP ("lml-r-" + [guid]::NewGuid())
  $url = "file:///" + (Join-Path $PSScriptRoot "test-routes.html").Replace('\','/') + "?mode=$mode"; if ($mods) { $url += "&m=$mods" }
  $html = & $edge --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp" --allow-file-access-from-files --virtual-time-budget=120000 --dump-dom $url 2>$null | Out-String
  $m = [regex]::Match($html, '<pre id="out">(.*?)</pre>', 'Singleline')
  if ($m.Success) { [System.Net.WebUtility]::HtmlDecode($m.Groups[1].Value) } else { "NO OUTPUT ($mode)" }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
