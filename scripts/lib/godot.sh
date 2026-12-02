# Localiza o descarga Godot 4 (POSIX sh).
# Requiere haber cargado scripts/lib/comun.sh. La versión está en
# scripts/versiones.conf y Godot se guarda en herramientas/ (no se versiona).

version_godot() {
    sed -n 's/^GODOT=//p' "$RAIZ/scripts/versiones.conf" | tr -d '\r'
}

# Directorio local de la versión del proyecto.
dir_godot() {
    echo "$RAIZ/herramientas/godot/$(version_godot)"
}

# Nombre del paquete oficial y ruta del ejecutable dentro de él.
paquete_godot() {
    v="$(version_godot)"
    case "$(sistema)-$(arquitectura)" in
        linux-x86_64) echo "Godot_v${v}-stable_linux.x86_64.zip Godot_v${v}-stable_linux.x86_64" ;;
        linux-arm64) echo "Godot_v${v}-stable_linux.arm64.zip Godot_v${v}-stable_linux.arm64" ;;
        macos-*) echo "Godot_v${v}-stable_macos.universal.zip Godot.app/Contents/MacOS/Godot" ;;
        windows-x86_64) echo "Godot_v${v}-stable_win64.exe.zip Godot_v${v}-stable_win64.exe" ;;
        *) fallo "no hay Godot oficial para $(sistema) $(arquitectura); indica uno con GODOT=ruta" ;;
    esac
}

# Descarga Godot, comprueba su suma SHA-512 y lo descomprime en herramientas/.
descargar_godot() {
    v="$(version_godot)"
    set -- $(paquete_godot)
    zip="$1"
    base="https://github.com/godotengine/godot/releases/download/${v}-stable"
    destino="$(dir_godot)"
    temporal="$RAIZ/herramientas/descarga"
    mkdir -p "$temporal"
    info "Descargando Godot $v ($zip)"
    descargar "$base/$zip" "$temporal/$zip"
    descargar "$base/SHA512-SUMS.txt" "$temporal/SHA512-SUMS.txt" 2>/dev/null
    esperada="$(grep " $zip\$" "$temporal/SHA512-SUMS.txt" | cut -d ' ' -f 1)"
    obtenida="$(sha512 "$temporal/$zip")"
    if [ -z "$obtenida" ] || [ -z "$esperada" ]; then
        aviso "no se pudo comprobar la suma SHA-512 de Godot"
    elif [ "$obtenida" != "$esperada" ]; then
        rm -f "$temporal/$zip"
        fallo "la suma SHA-512 de Godot no coincide; vuelve a intentarlo"
    fi
    descomprimir "$temporal/$zip" "$destino"
    chmod +x "$destino/$2" 2>/dev/null || true
    rm -rf "$temporal"
}

# Imprime la ruta del ejecutable de Godot. Orden: variable GODOT, copia local
# en herramientas/ y, si no hay ninguna, la descarga.
ruta_godot() {
    if [ -n "${GODOT:-}" ]; then
        [ -x "$GODOT" ] || fallo "GODOT=$GODOT no es un ejecutable"
        echo "$GODOT"
        return
    fi
    set -- $(paquete_godot)
    ejecutable="$(dir_godot)/$2"
    if [ ! -x "$ejecutable" ]; then
        descargar_godot >&2
    fi
    [ -x "$ejecutable" ] || fallo "no se encontró Godot tras la descarga"
    echo "$ejecutable"
}
