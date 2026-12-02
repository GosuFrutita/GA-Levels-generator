//! Rutas por omisión relativas a la raíz del proyecto.
//!
//! Las órdenes usan rutas como `assets`, `modelos/agente.rla` o `resultados`
//! cuando no se indica otra. Para que funcionen desde cualquier directorio se
//! resuelven contra la raíz del proyecto, que se busca en este orden:
//!
//! 1. El directorio actual, si es la raíz (las rutas quedan relativas y cortas).
//! 2. Los directorios que contienen al ejecutable (`raíz/target/release/nivelga`).
//! 3. Los directorios que contienen al directorio actual.
//!
//! La raíz es el primer directorio con `Cargo.toml` y la carpeta `assets`. Si no
//! se encuentra ninguno, las rutas se dejan relativas al directorio actual.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// ¿Es `dir` la raíz del proyecto?
fn is_root(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("assets").is_dir()
}

/// Busca la raíz del proyecto (vacía si es el directorio actual o si no se
/// encuentra).
fn find_root() -> PathBuf {
    if is_root(Path::new(".")) {
        return PathBuf::new();
    }
    let from_exe = std::env::current_exe().ok().and_then(|exe| {
        exe.ancestors()
            .skip(1)
            .find(|d| is_root(d))
            .map(Path::to_path_buf)
    });
    if let Some(root) = from_exe {
        return root;
    }
    std::env::current_dir()
        .ok()
        .and_then(|cwd| cwd.ancestors().find(|d| is_root(d)).map(Path::to_path_buf))
        .unwrap_or_default()
}

/// Raíz del proyecto (se calcula una sola vez).
pub fn root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(find_root)
}

/// Convierte una ruta relativa a la raíz del proyecto en una ruta utilizable
/// desde el directorio actual.
pub fn project(rel: &str) -> String {
    root().join(rel).to_string_lossy().into_owned()
}

/// La ruta indicada por el usuario o, si no hay ninguna, la ruta por omisión
/// relativa a la raíz del proyecto.
pub fn or_project(given: Option<String>, rel: &str) -> PathBuf {
    given.map_or_else(|| PathBuf::from(project(rel)), PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_raiz_contiene_los_recursos() {
        // Las pruebas se ejecutan desde la raíz del paquete.
        assert!(Path::new(&project("assets")).is_dir());
        assert!(Path::new(&project("Cargo.toml")).is_file());
    }
}
