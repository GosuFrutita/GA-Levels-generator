# Funciones compartidas por los scripts de Windows (PowerShell 5.1 o posterior).
# Se cargan con: . (Join-Path $PSScriptRoot 'lib\comun.ps1')
# Todas las rutas cuelgan de la raíz del repositorio o del perfil del usuario.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# PowerShell 5.1 no activa TLS 1.2 por omisión y GitHub lo exige.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Raiz = Split-Path -Parent (Split-Path -Parent $PSCommandPath)

function Info([string]$Texto) { Write-Host "==> $Texto" -ForegroundColor Cyan }
function Aviso([string]$Texto) { Write-Host "aviso: $Texto" -ForegroundColor Yellow }
function Fallo([string]$Texto) { Write-Host "error: $Texto" -ForegroundColor Red; exit 1 }

function Tiene([string]$Orden) { [bool](Get-Command $Orden -ErrorAction SilentlyContinue) }

function Get-Arquitectura {
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') { 'arm64' } else { 'x86_64' }
}

function Descargar([string]$Url, [string]$Destino) {
    Invoke-WebRequest -Uri $Url -OutFile $Destino -UseBasicParsing
}

# --- Rust ----------------------------------------------------------------------

function Get-DirCargo {
    if ($env:CARGO_HOME) { Join-Path $env:CARGO_HOME 'bin' } else { Join-Path $HOME '.cargo\bin' }
}

function Get-VersionRust {
    $linea = Select-String -Path (Join-Path $Raiz 'rust-toolchain.toml') -Pattern '^channel\s*=\s*"(.+)"'
    $linea.Matches[0].Groups[1].Value
}

# Instala rustup si falta y deja lista la versión de rust-toolchain.toml. En
# Windows x64 se usa la variante GNU, que trae su propio enlazador: así no hace
# falta instalar Visual Studio.
function Asegurar-Rust {
    $bin = Get-DirCargo
    if (-not (Tiene 'rustup') -and (Test-Path (Join-Path $bin 'rustup.exe'))) {
        $env:Path = "$bin;$env:Path"
    }
    if (-not (Tiene 'rustup')) {
        Info 'Instalando Rust con rustup (sin permisos de administrador)'
        $host_triple = if ((Get-Arquitectura) -eq 'arm64') { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-gnu' }
        $instalador = Join-Path $env:TEMP 'rustup-init.exe'
        $origen = if ((Get-Arquitectura) -eq 'arm64') { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }
        Descargar "https://static.rust-lang.org/rustup/dist/$origen/rustup-init.exe" $instalador
        & $instalador -y --profile minimal --default-toolchain none --default-host $host_triple
        if ($LASTEXITCODE -ne 0) { Fallo 'no se pudo instalar rustup' }
        Remove-Item $instalador -ErrorAction SilentlyContinue
        $env:Path = "$bin;$env:Path"
    } else {
        & rustup self update *> $null
    }
    $version = Get-VersionRust
    if ((Get-Arquitectura) -eq 'x86_64') {
        $env:RUSTUP_TOOLCHAIN = "$version-x86_64-pc-windows-gnu"
    } else {
        Aviso 'en Windows ARM64 Rust necesita las Build Tools de Visual Studio (C++)'
    }
    Info 'Preparando la versión de Rust del proyecto (rust-toolchain.toml)'
    $toolchain = if ($env:RUSTUP_TOOLCHAIN) { $env:RUSTUP_TOOLCHAIN } else { $version }
    & rustup toolchain install $toolchain --profile minimal -c clippy -c rustfmt
    if ($LASTEXITCODE -ne 0) { Fallo 'no se pudo instalar la versión de Rust del proyecto' }
    & rustc --version
}

function Get-BinarioNivelga { Join-Path $Raiz 'target\release\nivelga.exe' }

function Compilar-Nivelga {
    Info 'Compilando nivelga'
    Push-Location $Raiz
    try {
        & cargo build --release
        if ($LASTEXITCODE -ne 0) { Fallo 'la compilación falló' }
    } finally { Pop-Location }
}

# --- Godot ---------------------------------------------------------------------

function Get-VersionGodot {
    $linea = Select-String -Path (Join-Path $Raiz 'scripts\versiones.conf') -Pattern '^GODOT=(.+)$'
    $linea.Matches[0].Groups[1].Value.Trim()
}

# Ruta del ejecutable de Godot. Orden: variable GODOT, copia local en
# herramientas\ y, si no hay ninguna, la descarga oficial con su suma SHA-512.
function Get-RutaGodot {
    if ($env:GODOT) {
        if (-not (Test-Path $env:GODOT)) { Fallo "GODOT=$env:GODOT no existe" }
        return $env:GODOT
    }
    $v = Get-VersionGodot
    $destino = Join-Path $Raiz "herramientas\godot\$v"
    $exe = Join-Path $destino "Godot_v$v-stable_win64.exe"
    if (Test-Path $exe) { return $exe }

    $zip = "Godot_v$v-stable_win64.exe.zip"
    $base = "https://github.com/godotengine/godot/releases/download/$v-stable"
    $temporal = Join-Path $Raiz 'herramientas\descarga'
    New-Item -ItemType Directory -Force -Path $temporal | Out-Null
    Info "Descargando Godot $v ($zip)"
    Descargar "$base/$zip" (Join-Path $temporal $zip)
    Descargar "$base/SHA512-SUMS.txt" (Join-Path $temporal 'SHA512-SUMS.txt')
    $coincidencia = Select-String -Path (Join-Path $temporal 'SHA512-SUMS.txt') -Pattern " $([regex]::Escape($zip))$"
    $esperada = if ($coincidencia) { $coincidencia.Line.Split(' ')[0] } else { '' }
    if (-not $esperada) { Aviso 'no se pudo comprobar la suma SHA-512 de Godot' }
    $obtenida = (Get-FileHash -Algorithm SHA512 (Join-Path $temporal $zip)).Hash.ToLower()
    if ($esperada -and $obtenida -ne $esperada) { Fallo 'la suma SHA-512 de Godot no coincide; vuelve a intentarlo' }
    Expand-Archive -Force -Path (Join-Path $temporal $zip) -DestinationPath $destino
    Remove-Item -Recurse -Force $temporal
    if (-not (Test-Path $exe)) { Fallo 'no se encontró Godot tras la descarga' }
    return $exe
}
