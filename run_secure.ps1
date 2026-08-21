param(
    [int]$Port = 5001,
    [string]$Model = "openrouter/auto"
)

$python = Join-Path $PSScriptRoot "..\v312\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = "py"
}

$secureKey = Read-Host "Enter a rotated OpenRouter API key (input is hidden)" -AsSecureString
$keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)

try {
    $env:OPENROUTER_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer)
    $env:OPENROUTER_MODEL = $Model
    $env:PORT = $Port.ToString()
    $env:PYTHONUNBUFFERED = "1"

    if ($python -eq "py") {
        & py -3.12 app.py
    }
    else {
        & $python app.py
    }
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer)
    Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
}
