use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("Konfiguration {path}: {message}")]
    ConfigSyntax { path: PathBuf, message: String },
    #[error("Ungültige Konfiguration:\n{}", list(.0))]
    ConfigInvalid(Vec<String>),
    #[error("{path}: Bild nicht lesbar: {message}")]
    Decode { path: PathBuf, message: String },
    #[error("{path}: Bild nicht schreibbar: {message}")]
    Encode { path: PathBuf, message: String },
    #[error("{0}: Dateiformat wird nicht unterstützt")]
    UnsupportedFormat(PathBuf),
    #[error("{0}")]
    Plan(String),
    #[error("{0}")]
    Stack(String),
    #[error("GPU: {0}")]
    Gpu(String),
}

impl Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Error::Io {
            path: path.into(),
            source,
        }
    }
}

fn list(items: &[String]) -> String {
    items
        .iter()
        .map(|item| format!("  - {item}"))
        .collect::<Vec<_>>()
        .join("\n")
}
