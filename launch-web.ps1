param(
    [string]$Project = '',
    [string]$ProjectsDir = 'D:\03_DataSet\AutoMakeLabel-Web',
    [string]$ListenAddress = '127.0.0.1',
    [ValidateRange(1024, 65535)] [int]$Port = 8765,
    [string]$Subnet = '',
    [string]$Yolo = 'D:\03_DataSet\1\training\yolov8x-conveyor\weights\best.pt',
    [string]$Sam = (Join-Path $PSScriptRoot 'models\sam_vit_b_01ec64.pth')
)

$ErrorActionPreference = 'Stop'
$address = [Net.IPAddress]::Parse($ListenAddress)
if ($address.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork -or
    $address.Equals([Net.IPAddress]::Any)) {
    throw 'Choose a specific local IPv4 address.'
}
if (-not [Net.IPAddress]::IsLoopback($address) -and -not $Subnet) {
    throw 'Specify the local network in -Subnet when sharing outside localhost.'
}
if ($Subnet -and $Subnet -notmatch '^\d{1,3}(\.\d{1,3}){3}/\d{1,2}$') {
    throw 'Use an IPv4 subnet in CIDR format.'
}
if ($Project) {
    $projectFolder = (Resolve-Path -LiteralPath $Project).Path
    if (-not (Test-Path -LiteralPath (Join-Path $projectFolder 'project.json') -PathType Leaf)) {
        throw 'No AutoMakeLabel project.json was found.'
    }
}
$python = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')).Path
$logDir = Join-Path $PSScriptRoot 'artifacts'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$tokenFile = Join-Path $logDir ('web-access-{0}.txt' -f $Port)
$url = 'http://{0}:{1}/' -f ($ListenAddress, $Port)

function Test-Workbench {
    if (-not (Test-Path -LiteralPath $tokenFile)) { return $false }
    $code = (Get-Content -LiteralPath $tokenFile -Raw).Trim()
    try {
        $result = Invoke-RestMethod -Uri ($url + 'api/projects') -Headers @{Authorization = "Bearer $code"} -TimeoutSec 3
        return $result.imports
    } catch {
        return $false
    }
}

if (-not (Test-Workbench)) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw 'The port is already in use. Choose a different port.'
    }
    $arguments = '-m makelabel.web --projects-dir "{0}" --host {1} --port {2} --token-file "{3}" --yolo "{4}" --sam "{5}"' -f (
        $ProjectsDir, $ListenAddress, $Port, $tokenFile, $Yolo, $Sam
    )
    if ($Project) { $arguments += ' --project "{0}"' -f $projectFolder }
    $originalYolo = Join-Path $PSScriptRoot 'models\stone.pt'
    if ((Test-Path -LiteralPath $originalYolo) -and $originalYolo -ne $Yolo) {
        $arguments += ' --yolo-option "{0}"' -f $originalYolo
    }
    if ($Subnet) { $arguments += " --subnet $Subnet" }
    $launchOptions = @{
        FilePath = $python
        ArgumentList = $arguments
        WorkingDirectory = $PSScriptRoot
        WindowStyle = 'Hidden'
        RedirectStandardOutput = (Join-Path $logDir "web-$Port.log")
        RedirectStandardError = (Join-Path $logDir "web-$Port.err")
        PassThru = $true
    }
    $service = Start-Process @launchOptions
    $ready = $false
    for ($attempt = 0; $attempt -lt 20 -and -not $service.HasExited; $attempt++) {
        Start-Sleep -Milliseconds 350
        if (Test-Workbench) { $ready = $true; break }
    }
    if (-not $ready) { throw "Web workbench did not start. Check artifacts\web-$Port.err." }
}
$code = (Get-Content -LiteralPath $tokenFile -Raw).Trim()
"$url#$code"
