#!/bin/sh
# Deja el proyecto listo en cualquier equipo con Linux, macOS o Git Bash en
# Windows: instala o actualiza Rust, compila nivelga y descarga Godot.
# Uso: sh scripts/preparar.sh [--sin-godot]
# No necesita permisos de administrador. Todo se guarda dentro del repositorio
# (target/ y herramientas/) salvo Rust, que va a ~/.cargo y ~/.rustup.
set -eu
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
. "$RAIZ/scripts/lib/comun.sh"
. "$RAIZ/scripts/lib/rust.sh"
. "$RAIZ/scripts/lib/godot.sh"

con_godot=1
for a in "$@"; do
    case "$a" in
        --sin-godot) con_godot=0 ;;
        *) fallo "opción desconocida: $a (uso: sh scripts/preparar.sh [--sin-godot])" ;;
    esac
done

asegurar_rust
compilar_nivelga
if [ "$con_godot" = 1 ]; then
    godot="$(ruta_godot)"
    info "Godot listo: $godot"
fi

info "Todo listo. Prueba por ejemplo:"
echo "  sh scripts/jugar.sh                                 # juego en Godot"
echo "  cargo run --release -- evolucionar --semilla 3      # evolucionar un nivel"
echo "  cargo run --release -- ayuda                        # todas las órdenes"
