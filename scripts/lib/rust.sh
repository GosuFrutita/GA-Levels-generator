# Instala o actualiza Rust y compila nivelga (POSIX sh).
# Requiere haber cargado scripts/lib/comun.sh. La versión de Rust la fija
# rust-toolchain.toml en la raíz del repositorio: rustup la descarga sola.

# Carga el entorno de cargo si rustup se instaló pero aún no está en el PATH.
cargar_entorno_cargo() {
    entorno="${CARGO_HOME:-$HOME/.cargo}/env"
    if ! tiene cargo && [ -f "$entorno" ]; then
        # shellcheck disable=SC1090
        . "$entorno"
    fi
    if ! tiene cargo && [ -d "${CARGO_HOME:-$HOME/.cargo}/bin" ]; then
        PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
        export PATH
    fi
}

# Comprueba que haya un enlazador de C, que rustc necesita en Linux y macOS.
comprobar_enlazador() {
    if [ "$(sistema)" = windows ] || tiene cc || tiene gcc || tiene clang; then
        return
    fi
    case "$(sistema)" in
        macos) fallo "falta el enlazador de C; instálalo con: xcode-select --install" ;;
        *) fallo "falta el enlazador de C; instálalo, por ejemplo con:
  Debian o Ubuntu: sudo apt install build-essential
  Fedora:          sudo dnf install gcc
  Arch:            sudo pacman -S base-devel" ;;
    esac
}

# Instala rustup si no está y deja lista la versión de rust-toolchain.toml.
asegurar_rust() {
    cargar_entorno_cargo
    if ! tiene rustup; then
        if tiene cargo; then
            aviso "hay cargo pero no rustup; se usará la versión instalada (se necesita Rust 1.100 o posterior)"
            return
        fi
        info "Instalando Rust con rustup (sin permisos de administrador)"
        instalador="$(mktemp)"
        descargar https://sh.rustup.rs "$instalador"
        # rustup añade cargo al PATH del perfil de la terminal para las sesiones
        # nuevas; en esta se carga a mano.
        sh "$instalador" -y --profile minimal --default-toolchain none
        rm -f "$instalador"
        cargar_entorno_cargo
        tiene rustup || fallo "no se pudo instalar rustup"
    else
        # Un rustup antiguo no entiende algunos campos de rust-toolchain.toml.
        rustup self update >/dev/null 2>&1 || true
    fi
    info "Preparando la versión de Rust del proyecto (rust-toolchain.toml)"
    (cd "$RAIZ" && { rustup toolchain install >/dev/null 2>&1 || cargo --version >/dev/null; }) ||
        fallo "no se pudo instalar la versión de Rust del proyecto"
    (cd "$RAIZ" && rustc --version)
}

# Compila nivelga en modo release (casi instantáneo si ya está al día).
compilar_nivelga() {
    comprobar_enlazador
    info "Compilando nivelga"
    (cd "$RAIZ" && cargo build --release) || fallo "la compilación falló"
}
