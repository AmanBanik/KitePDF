#![forbid(unsafe_code)]
//! ISO 32000-2 AES-256 (`V = 5`, `R = 6`) PDF encryption, R2–R6 decryption,
//! and 6-character permutation passcode policy for `KitePDF`.

pub mod passcode;
pub mod pdf_crypto;

pub use passcode::{
    constant_time_eq_secret, live_validation_status, validate_and_wrap, PasscodeError,
    PasscodeProgress, ProtectionMode,
};
pub use pdf_crypto::{
    decrypt_pdf_bytes, encrypt_pdf_bytes, encrypt_pdf_file, inspect_encryption_status, CryptoError,
    EncryptOptions, EncryptionInfo, PdfPermissions,
};
