#!/bin/sh
# Lanza el juego en Godot para probar los niveles generados por nivelga.
# Uso: sh scripts/jugar.sh                     (menú: modo infinito o evolución)
#      sh scripts/jugar.sh --nivel=RUTA.json   (un nivel concreto)
# Si falta algo lo prepara solo: instala Rust, compila nivelga y descarga
# Godot en herramientas/. Para usar otro Godot indica su ruta con GODOT=ruta.
set -eu
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
. "$RAIZ/scripts/lib/comun.sh"
. "$RAIZ/scripts/lib/rust.sh"
. "$RAIZ/scripts/lib/godot.sh"

asegurar_rust
compilar_nivelga
godot="$(ruta_godot)"
exec "$godot" --path "$RAIZ/godot" -- "$@"
