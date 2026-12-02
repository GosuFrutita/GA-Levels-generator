# Deja el proyecto listo en Windows: instala o actualiza Rust, compila nivelga
# y descarga Godot en herramientas\. No necesita permisos de administrador.
# Uso: powershell -ExecutionPolicy Bypass -File scripts\preparar.ps1 [-SinGodot]
#  o:  doble clic en scripts\preparar.cmd
param([switch]$SinGodot)
. (Join-Path $PSScriptRoot 'lib\comun.ps1')

Asegurar-Rust
Compilar-Nivelga
if (-not $SinGodot) {
    $godot = Get-RutaGodot
    Info "Godot listo: $godot"
}

Info 'Todo listo. Prueba por ejemplo:'
Write-Host '  scripts\jugar.cmd                                   # juego en Godot'
Write-Host '  cargo run --release -- evolucionar --semilla 3      # evolucionar un nivel'
Write-Host '  cargo run --release -- ayuda                        # todas las órdenes'
Write-Host '(en una terminal nueva cargo ya estará en el PATH)'
