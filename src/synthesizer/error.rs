use thiserror::Error;

#[derive(Error, Debug)]
pub enum SynthesizerError {
    #[error("Resource '{0}' not found in scene specification")]
    ResourceNotFound(String),
}
