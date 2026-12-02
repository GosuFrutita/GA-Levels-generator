# Utilidades compartidas por los scripts de nivelga (POSIX sh).
# Se cargan con `. scripts/lib/comun.sh` después de definir RAIZ, la raíz del
# repositorio. Ninguna ruta es absoluta: todo cuelga de RAIZ o de $HOME.

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
aviso() { printf '\033[1;33maviso:\033[0m %s\n' "$*" >&2; }
fallo() {
    printf '\033[1;31merror:\033[0m %s\n' "$*" >&2
    exit 1
}

tiene() { command -v "$1" >/dev/null 2>&1; }

# Sistema operativo: linux, macos o windows (Git Bash, MSYS2 o Cygwin).
sistema() {
    case "$(uname -s)" in
        Linux*) echo linux ;;
        Darwin*) echo macos ;;
        MINGW* | MSYS* | CYGWIN*) echo windows ;;
        *) fallo "sistema no soportado: $(uname -s)" ;;
    esac
}

# Arquitectura: x86_64 o arm64.
arquitectura() {
    case "$(uname -m)" in
        x86_64 | amd64) echo x86_64 ;;
        aarch64 | arm64) echo arm64 ;;
        *) fallo "arquitectura no soportada: $(uname -m)" ;;
    esac
}

# Ruta del ejecutable de nivelga dentro del repositorio.
binario_nivelga() {
    if [ "$(sistema)" = windows ]; then
        echo "$RAIZ/target/release/nivelga.exe"
    else
        echo "$RAIZ/target/release/nivelga"
    fi
}

# descargar URL DESTINO: con curl o, si no está, con wget.
descargar() {
    if tiene curl; then
        curl --proto '=https' --tlsv1.2 -fL --retry 3 --progress-bar -o "$2" "$1"
    elif tiene wget; then
        wget -q --show-progress -O "$2" "$1"
    else
        fallo "hace falta curl o wget para descargar $1"
    fi
}

# Imprime la suma SHA-512 de un archivo (vacío si no hay herramienta).
sha512() {
    if tiene sha512sum; then
        sha512sum "$1" | cut -d ' ' -f 1
    elif tiene shasum; then
        shasum -a 512 "$1" | cut -d ' ' -f 1
    fi
}

# descomprimir ZIP DIRECTORIO: con unzip, bsdtar o Python, lo que haya.
descomprimir() {
    mkdir -p "$2"
    if tiene unzip; then
        unzip -q -o "$1" -d "$2"
    elif tiene bsdtar; then
        bsdtar -xf "$1" -C "$2"
    elif tiene python3; then
        python3 -m zipfile -e "$1" "$2"
    else
        fallo "hace falta unzip, bsdtar o python3 para descomprimir $1"
    fi
}
