# Lanza el juego en Godot en Windows. Si falta algo lo prepara solo: instala
# Rust, compila nivelga y descarga Godot en herramientas\.
# Uso: powershell -ExecutionPolicy Bypass -File scripts\jugar.ps1 [--nivel=RUTA.json]
#  o:  doble clic en scripts\jugar.cmd
# Para usar otro Godot indica su ruta en la variable de entorno GODOT.
. (Join-Path $PSScriptRoot 'lib\comun.ps1')

Asegurar-Rust
Compilar-Nivelga
$godot = Get-RutaGodot
& $godot --path (Join-Path $Raiz 'godot') -- @args
exit $LASTEXITCODE
