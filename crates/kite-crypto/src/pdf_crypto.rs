//! ISO 32000-2 AES-256 (`V = 5`, `R = 6`) PDF encryption and R2–R6 decryption.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use lopdf::encryption::crypt_filters::{Aes256CryptFilter, CryptFilter};
use lopdf::encryption::{DecryptionError, EncryptionState, EncryptionVersion, Permissions};
use lopdf::{Dictionary, Document, Error as LopdfError, LoadOptions, Object, StringFormat};
use thiserror::Error;
use zeroize::Zeroizing;

use crate::passcode::{validate_and_wrap, PasscodeError, ProtectionMode};

/// Number of random bytes generated for the AES-256 file encryption key.
const FILE_ENCRYPTION_KEY_LEN: usize = 32;
/// Number of random bytes generated when synthesizing a missing PDF trailer `/ID`.
const FILE_ID_LEN: usize = 16;
/// Lowercase hexadecimal lookup table for secret-safe encoding without formatter overhead.
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
/// Maximum input PDF file size accepted by [`encrypt_pdf_file`] (256 MiB).
const MAX_CRYPTO_PDF_INPUT_BYTES: u64 = 256 * 1024 * 1024;
/// Monotonic sequence counter used to create unique atomic-write temporary files.
static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Errors produced during PDF encryption, decryption, or encryption inspection.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CryptoError {
    /// Passcode or passphrase validation failed.
    #[error(transparent)]
    Passcode(#[from] PasscodeError),
    /// Supplied user or owner password did not authenticate the PDF.
    #[error("incorrect password for encrypted PDF")]
    WrongPassword,
    /// Attempted to encrypt a PDF document that is already encrypted.
    #[error("PDF document is already encrypted")]
    AlreadyEncrypted,
    /// PDF uses an unsupported security handler, version, or revision.
    #[error("unsupported PDF encryption scheme: {0}")]
    UnsupportedEncryption(String),
    /// Operating system CSPRNG failed to supply cryptographic entropy.
    #[error("failed to obtain cryptographic entropy: {0}")]
    EntropyFailed(String),
    /// Input bytes could not be parsed as a conforming PDF or lacked expected structure.
    #[error("malformed PDF input: {0}")]
    MalformedPdf(String),
    /// Filesystem or stream I/O error while reading or writing PDF bytes.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Summary of the encryption metadata present on a PDF document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncryptionInfo {
    /// `true` if the PDF declares an `/Encrypt` dictionary in its trailer.
    pub is_encrypted: bool,
    /// Security handler `/V` algorithm code (`1`, `2`, `4`, or `5`), if present.
    pub version: Option<i64>,
    /// Security handler `/R` revision (`2`..=`6`), if present.
    pub revision: Option<i64>,
    /// Encryption key length in bits (e.g. `40`, `128`, or `256`), if determinable.
    pub key_length_bits: Option<u32>,
}

/// Granular usage permissions enforced by standard PDF viewers on encrypted documents.
///
/// Defaults to allowing printing and accessibility text extraction (`COPYABLE_FOR_ACCESSIBILITY`),
/// while restricting modification, copying, annotation editing, and page assembly.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors discrete ISO 32000 PDF permission flags for caller configuration"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfPermissions {
    /// Allow printing the document (`PRINTABLE`).
    pub printable: bool,
    /// Allow modifying document contents (`MODIFIABLE`).
    pub modifiable: bool,
    /// Allow copying or extracting text and graphics (`COPYABLE`).
    pub copyable: bool,
    /// Allow adding or modifying annotations and filling form fields (`ANNOTABLE` / `FILLABLE`).
    pub annotable: bool,
    /// Allow inserting, rotating, or deleting pages (`ASSEMBLABLE`).
    pub assemblable: bool,
    /// Allow high-resolution printing when [`Self::printable`] is set (`PRINTABLE_IN_HIGH_QUALITY`).
    pub high_quality_print: bool,
}

impl Default for PdfPermissions {
    fn default() -> Self {
        Self {
            printable: true,
            modifiable: false,
            copyable: false,
            annotable: false,
            assemblable: false,
            high_quality_print: false,
        }
    }
}

impl PdfPermissions {
    /// Returns a permission set with every supported capability enabled.
    pub fn allow_all() -> Self {
        Self {
            printable: true,
            modifiable: true,
            copyable: true,
            annotable: true,
            assemblable: true,
            high_quality_print: true,
        }
    }

    /// Returns a permission set with all optional capabilities disabled.
    ///
    /// Note that `COPYABLE_FOR_ACCESSIBILITY` remains set when converted to
    /// `lopdf::encryption::Permissions`, per ISO 32000-2 backward-compatibility rules.
    pub fn restricted() -> Self {
        Self {
            printable: false,
            modifiable: false,
            copyable: false,
            annotable: false,
            assemblable: false,
            high_quality_print: false,
        }
    }
}

impl From<PdfPermissions> for Permissions {
    fn from(value: PdfPermissions) -> Self {
        let mut perms = Permissions::COPYABLE_FOR_ACCESSIBILITY;
        if value.printable {
            perms |= Permissions::PRINTABLE;
        }
        if value.modifiable {
            perms |= Permissions::MODIFIABLE;
        }
        if value.copyable {
            perms |= Permissions::COPYABLE;
        }
        if value.annotable {
            perms |= Permissions::ANNOTABLE | Permissions::FILLABLE;
        }
        if value.assemblable {
            perms |= Permissions::ASSEMBLABLE;
        }
        if value.high_quality_print {
            perms |= Permissions::PRINTABLE_IN_HIGH_QUALITY;
        }
        perms
    }
}

/// Options controlling ISO 32000-2 AES-256 (`V = 5`, `R = 6`) PDF encryption.
///
/// The [`fmt::Debug`] implementation redacts all password fields as `"[REDACTED]"`.
#[derive(Clone)]
pub struct EncryptOptions {
    /// User passcode or passphrase required to open and decrypt the document.
    pub user_passcode: Zeroizing<String>,
    /// Optional owner passphrase granting full permissions.
    ///
    /// When `None`, a random 32-byte hex secret is generated via the OS CSPRNG so
    /// the owner lock is distinct from [`Self::user_passcode`].
    pub owner_passphrase: Option<Zeroizing<String>>,
    /// Validation policy applied to [`Self::user_passcode`].
    pub mode: ProtectionMode,
    /// Usage permissions enforced for user-level access.
    pub permissions: PdfPermissions,
    /// Whether the document-level `/Metadata` stream is encrypted.
    pub encrypt_metadata: bool,
}

impl fmt::Debug for EncryptOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncryptOptions")
            .field("user_passcode", &"[REDACTED]")
            .field(
                "owner_passphrase",
                &self.owner_passphrase.as_ref().map(|_| "[REDACTED]"),
            )
            .field("mode", &self.mode)
            .field("permissions", &self.permissions)
            .field("encrypt_metadata", &self.encrypt_metadata)
            .finish()
    }
}

/// Encrypts in-memory PDF bytes with ISO 32000-2 AES-256 (`V = 5`, `R = 6`).
///
/// Validates `opts.user_passcode` against `opts.mode`, validates `opts.owner_passphrase`
/// if provided (or generates a CSPRNG 32-byte hex owner secret when `None`), ensures the
/// trailer carries a `/ID` array, and writes the encrypted PDF to a new byte buffer.
///
/// # Errors
///
/// Returns:
/// - [`CryptoError::Passcode`] if `opts.user_passcode` or `opts.owner_passphrase` fails policy validation.
/// - [`CryptoError::EntropyFailed`] if the OS CSPRNG fails to generate keys or file IDs.
/// - [`CryptoError::AlreadyEncrypted`] if `pdf_bytes` already represents an encrypted PDF.
/// - [`CryptoError::MalformedPdf`] if `pdf_bytes` cannot be parsed as a valid PDF.
/// - [`CryptoError::Io`] if serializing the encrypted document fails.
pub fn encrypt_pdf_bytes(pdf_bytes: &[u8], opts: &EncryptOptions) -> Result<Vec<u8>, CryptoError> {
    let user_secret = validate_and_wrap(&opts.user_passcode, opts.mode)?;
    let owner_secret = resolve_owner_secret(opts.owner_passphrase.as_ref(), opts.mode)?;

    let mut file_encryption_key = Zeroizing::new([0u8; FILE_ENCRYPTION_KEY_LEN]);
    getrandom::fill(&mut *file_encryption_key)
        .map_err(|err| CryptoError::EntropyFailed(err.to_string()))?;

    let mut doc = Document::load_mem(pdf_bytes).map_err(map_lopdf_error)?;
    if doc.is_encrypted() || doc.was_encrypted() {
        return Err(CryptoError::AlreadyEncrypted);
    }

    ensure_trailer_file_id(&mut doc)?;

    let mut crypt_filters: BTreeMap<Vec<u8>, Arc<dyn CryptFilter>> = BTreeMap::new();
    crypt_filters.insert(b"StdCF".to_vec(), Arc::new(Aes256CryptFilter));

    let version = EncryptionVersion::V5 {
        encrypt_metadata: opts.encrypt_metadata,
        crypt_filters,
        file_encryption_key: &*file_encryption_key,
        stream_filter: b"StdCF".to_vec(),
        string_filter: b"StdCF".to_vec(),
        owner_password: owner_secret.as_str(),
        user_password: user_secret.as_str(),
        permissions: opts.permissions.into(),
    };

    let state = EncryptionState::try_from(version).map_err(map_lopdf_error)?;
    doc.encrypt(&state).map_err(map_lopdf_error)?;

    let mut encrypted = Vec::new();
    doc.save_to(&mut encrypted).map_err(CryptoError::Io)?;
    Ok(encrypted)
}

/// Reads a PDF from `input` (up to 256 MiB), encrypts it using [`encrypt_pdf_bytes`],
/// and writes it atomically to `output`.
///
/// # Errors
///
/// Returns [`CryptoError::Io`] if `input` exceeds 256 MiB, reading `input` fails, or
/// writing `output` fails, or any [`CryptoError`] produced by [`encrypt_pdf_bytes`].
pub fn encrypt_pdf_file(
    input: &Path,
    output: &Path,
    opts: &EncryptOptions,
) -> Result<(), CryptoError> {
    let meta = std::fs::metadata(input)?;
    if meta.len() > MAX_CRYPTO_PDF_INPUT_BYTES {
        return Err(CryptoError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "input PDF '{}' is {} bytes, exceeding the {MAX_CRYPTO_PDF_INPUT_BYTES}-byte limit",
                input.display(),
                meta.len()
            ),
        )));
    }
    let pdf_bytes = std::fs::read(input)?;
    let encrypted = encrypt_pdf_bytes(&pdf_bytes, opts)?;
    write_file_atomically(output, &encrypted)?;
    Ok(())
}

fn write_file_atomically(output: &Path, bytes: &[u8]) -> std::io::Result<()> {
    const MAX_TEMP_ATTEMPTS: usize = 16;

    let parent = match output.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        Some(_) => Path::new("."),
        None => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("output path '{}' has no parent directory", output.display()),
            ));
        }
    };
    let pid = std::process::id();

    for _ in 0..MAX_TEMP_ATTEMPTS {
        let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".kite_crypto_{pid}_{seq}.tmp"));

        let mut open_opts = std::fs::OpenOptions::new();
        open_opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.mode(0o600);
        }

        match open_opts.open(&tmp_path) {
            Ok(mut file) => {
                let write_res = file.write_all(bytes).and_then(|()| file.flush());
                drop(file);
                if let Err(err) = write_res {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err);
                }
                if let Err(err) = std::fs::rename(&tmp_path, output) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err);
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "unable to allocate unique temporary file for atomic PDF write",
    ))
}

/// Decrypts an R2–R6 password-protected PDF and returns plaintext PDF bytes with `/Encrypt` stripped.
///
/// Supports both user and owner passwords across legacy RC4/AES-128 (R2–R4) and modern
/// AES-256 (R5–R6) security handlers.
///
/// # Errors
///
/// Returns:
/// - [`CryptoError::WrongPassword`] if `password` does not match the document's user or owner key.
/// - [`CryptoError::UnsupportedEncryption`] if the PDF uses a non-Standard handler or unsupported version/revision.
/// - [`CryptoError::MalformedPdf`] if `pdf_bytes` is not encrypted or is malformed.
/// - [`CryptoError::Io`] if serializing the decrypted document fails.
pub fn decrypt_pdf_bytes(
    pdf_bytes: &[u8],
    password: &Zeroizing<String>,
) -> Result<Vec<u8>, CryptoError> {
    match Document::load_mem_with_options(pdf_bytes, LoadOptions::with_password(password.as_str()))
    {
        Ok(mut doc) => {
            if !doc.was_encrypted() && !doc.is_encrypted() {
                return Err(CryptoError::MalformedPdf(
                    "PDF document is not encrypted".to_owned(),
                ));
            }
            if doc.is_encrypted() {
                doc.decrypt(password.as_str()).map_err(map_lopdf_error)?;
            }
            doc.trailer.remove(b"Encrypt");

            let mut decrypted = Vec::new();
            doc.save_to(&mut decrypted).map_err(CryptoError::Io)?;
            Ok(decrypted)
        }
        Err(LopdfError::InvalidPassword) => Err(diagnose_password_failure(pdf_bytes, password)),
        Err(err) => Err(map_lopdf_error(err)),
    }
}

/// Inspects the encryption header of an in-memory PDF without requiring a password.
///
/// # Errors
///
/// Returns [`CryptoError::MalformedPdf`] if `pdf_bytes` cannot be parsed as a PDF document.
pub fn inspect_encryption_status(pdf_bytes: &[u8]) -> Result<EncryptionInfo, CryptoError> {
    let doc = Document::load_mem(pdf_bytes).map_err(map_lopdf_error)?;

    if let Ok(encrypt_dict) = doc.get_encrypted() {
        let version = encrypt_dict.get(b"V").ok().and_then(|o| o.as_i64().ok());
        let revision = encrypt_dict.get(b"R").ok().and_then(|o| o.as_i64().ok());
        let key_length_bits = extract_key_length_bits(encrypt_dict, version);
        return Ok(EncryptionInfo {
            is_encrypted: true,
            version,
            revision,
            key_length_bits,
        });
    }

    if let Some(state) = doc.encryption_state.as_ref() {
        let version = Some(state.version());
        let revision = Some(state.revision());
        let key_length_bits = state
            .key_length()
            .and_then(|len| u32::try_from(len).ok())
            .or_else(|| default_key_length_bits(version));
        return Ok(EncryptionInfo {
            is_encrypted: true,
            version,
            revision,
            key_length_bits,
        });
    }

    if doc.trailer.has(b"Encrypt") {
        return Ok(EncryptionInfo {
            is_encrypted: true,
            version: None,
            revision: None,
            key_length_bits: None,
        });
    }

    Ok(EncryptionInfo {
        is_encrypted: false,
        version: None,
        revision: None,
        key_length_bits: None,
    })
}

fn resolve_owner_secret(
    owner_passphrase: Option<&Zeroizing<String>>,
    mode: ProtectionMode,
) -> Result<Zeroizing<String>, CryptoError> {
    if let Some(owner) = owner_passphrase {
        match mode {
            ProtectionMode::QuickPermutation6 => {
                match validate_and_wrap(owner, ProtectionMode::QuickPermutation6) {
                    Ok(wrapped) => Ok(wrapped),
                    Err(quick_err) => {
                        if owner.chars().count() >= 10 {
                            Ok(validate_and_wrap(owner, ProtectionMode::StrongPassphrase)?)
                        } else {
                            Err(CryptoError::Passcode(quick_err))
                        }
                    }
                }
            }
            ProtectionMode::StrongPassphrase => {
                Ok(validate_and_wrap(owner, ProtectionMode::StrongPassphrase)?)
            }
        }
    } else {
        generate_owner_secret()
    }
}

fn generate_owner_secret() -> Result<Zeroizing<String>, CryptoError> {
    let mut raw = Zeroizing::new([0u8; FILE_ENCRYPTION_KEY_LEN]);
    getrandom::fill(&mut *raw).map_err(|err| CryptoError::EntropyFailed(err.to_string()))?;

    let mut hex = Zeroizing::new(String::with_capacity(FILE_ENCRYPTION_KEY_LEN * 2));
    for &byte in raw.iter() {
        hex.push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
        hex.push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
    }
    Ok(hex)
}

fn ensure_trailer_file_id(doc: &mut Document) -> Result<(), CryptoError> {
    if doc.trailer.has(b"ID") {
        return Ok(());
    }
    let mut id = [0u8; FILE_ID_LEN];
    getrandom::fill(&mut id).map_err(|err| CryptoError::EntropyFailed(err.to_string()))?;
    let id_bytes = id.to_vec();
    doc.trailer.set(
        b"ID",
        Object::Array(vec![
            Object::String(id_bytes.clone(), StringFormat::Hexadecimal),
            Object::String(id_bytes, StringFormat::Hexadecimal),
        ]),
    );
    Ok(())
}

fn diagnose_password_failure(pdf_bytes: &[u8], password: &Zeroizing<String>) -> CryptoError {
    let Ok(doc) = Document::load_mem(pdf_bytes) else {
        return CryptoError::WrongPassword;
    };
    if !doc.is_encrypted() {
        return CryptoError::MalformedPdf("PDF document is not encrypted".to_owned());
    }
    match doc.authenticate_password(password.as_str()) {
        Ok(()) => CryptoError::WrongPassword,
        Err(err) => map_lopdf_error(err),
    }
}

fn extract_key_length_bits(encrypt_dict: &Dictionary, version: Option<i64>) -> Option<u32> {
    encrypt_dict
        .get(b"Length")
        .ok()
        .and_then(|o| o.as_i64().ok())
        .and_then(|n| u32::try_from(n).ok())
        .or_else(|| default_key_length_bits(version))
}

fn default_key_length_bits(version: Option<i64>) -> Option<u32> {
    match version {
        Some(1) => Some(40),
        Some(4) => Some(128),
        Some(5) => Some(256),
        _ => None,
    }
}

fn map_lopdf_error(err: LopdfError) -> CryptoError {
    match err {
        LopdfError::InvalidPassword => CryptoError::WrongPassword,
        LopdfError::AlreadyEncrypted => CryptoError::AlreadyEncrypted,
        LopdfError::UnsupportedSecurityHandler(handler) => CryptoError::UnsupportedEncryption(
            format!("security handler {}", String::from_utf8_lossy(&handler)),
        ),
        LopdfError::IO(io_err) => CryptoError::Io(io_err),
        LopdfError::Decryption(dec_err) => match dec_err {
            DecryptionError::IncorrectPassword => CryptoError::WrongPassword,
            DecryptionError::UnsupportedEncryption
            | DecryptionError::UnsupportedVersion
            | DecryptionError::UnsupportedRevision => {
                CryptoError::UnsupportedEncryption(dec_err.to_string())
            }
            other => CryptoError::MalformedPdf(other.to_string()),
        },
        other => CryptoError::MalformedPdf(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use lopdf::content::{Content, Operation};
    use lopdf::dictionary;
    use lopdf::encryption::crypt_filters::{Aes128CryptFilter, CryptFilter};
    use lopdf::encryption::{EncryptionState, EncryptionVersion, Permissions};
    use lopdf::{Document, Object, Stream};

    use super::*;

    #[derive(Clone, Copy)]
    enum TrailerIdMode {
        WithId,
        WithoutId,
    }

    fn build_sample_pdf(trailer_id: TrailerIdMode) -> Vec<u8> {
        let mut doc = Document::with_version("1.7");
        let page_tree_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! {
                "F1" => font_id,
            },
        });
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 12.into()]),
                Operation::new("Td", vec![72.into(), 720.into()]),
                Operation::new("Tj", vec![Object::string_literal("KitePDF Confidential")]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(
            dictionary! {},
            content.encode().expect("encode"),
        ));
        let first_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => page_tree_id,
            "Contents" => content_id,
        });
        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![first_page_id.into()],
            "Count" => 1,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        };
        doc.objects.insert(page_tree_id, Object::Dictionary(pages));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => page_tree_id,
        });
        doc.trailer.set("Root", catalog_id);
        if matches!(trailer_id, TrailerIdMode::WithId) {
            doc.trailer.set(
                "ID",
                Object::Array(vec![
                    Object::String(vec![0x11; 16], StringFormat::Hexadecimal),
                    Object::String(vec![0x11; 16], StringFormat::Hexadecimal),
                ]),
            );
        }
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save sample pdf");
        bytes
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy AES-256 R6 KDF and flate2 PDF loops are slow under Miri; covered by nextest"
    )]
    fn roundtrip_aes256_quick_permutation_without_existing_id() {
        let plain = build_sample_pdf(TrailerIdMode::WithoutId);
        assert_eq!(
            inspect_encryption_status(&plain).expect("inspect plain"),
            EncryptionInfo {
                is_encrypted: false,
                version: None,
                revision: None,
                key_length_bits: None,
            }
        );

        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("9xK2m4".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let encrypted = encrypt_pdf_bytes(&plain, &opts).expect("encrypt v5");

        let info = inspect_encryption_status(&encrypted).expect("inspect encrypted");
        assert_eq!(
            info,
            EncryptionInfo {
                is_encrypted: true,
                version: Some(5),
                revision: Some(6),
                key_length_bits: Some(256),
            }
        );

        let enc_doc = Document::load_mem(&encrypted).expect("load encrypted header");
        assert!(enc_doc.is_encrypted());
        assert!(enc_doc.trailer.has(b"ID"));

        let wrong_pass = Zeroizing::new("9xK2m5".to_owned());
        assert!(matches!(
            decrypt_pdf_bytes(&encrypted, &wrong_pass),
            Err(CryptoError::WrongPassword)
        ));

        let right_pass = Zeroizing::new("9xK2m4".to_owned());
        let decrypted = decrypt_pdf_bytes(&encrypted, &right_pass).expect("decrypt v5");
        assert_eq!(
            inspect_encryption_status(&decrypted).expect("inspect decrypted"),
            EncryptionInfo {
                is_encrypted: false,
                version: None,
                revision: None,
                key_length_bits: None,
            }
        );

        let dec_doc = Document::load_mem(&decrypted).expect("load decrypted");
        assert!(!dec_doc.is_encrypted());
        assert_eq!(dec_doc.get_pages().len(), 1);
        let text = dec_doc.extract_text(&[1]).expect("extract text");
        assert!(text.contains("KitePDF Confidential"));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy AES-256 R6 KDF and flate2 PDF loops are slow under Miri; covered by nextest"
    )]
    fn roundtrip_strong_passphrase_and_owner_unlock() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("KitePDF-üñîçødé-2026!".to_owned()),
            owner_passphrase: Some(Zeroizing::new("OwnerMasterKey-2026!".to_owned())),
            mode: ProtectionMode::StrongPassphrase,
            permissions: PdfPermissions::allow_all(),
            encrypt_metadata: false,
        };
        let encrypted = encrypt_pdf_bytes(&plain, &opts).expect("encrypt strong");

        let owner_unlock = decrypt_pdf_bytes(
            &encrypted,
            &Zeroizing::new("OwnerMasterKey-2026!".to_owned()),
        )
        .expect("owner passphrase must unlock");
        let dec_doc = Document::load_mem(&owner_unlock).expect("load owner unlocked");
        assert!(!dec_doc.is_encrypted());
        assert_eq!(dec_doc.get_pages().len(), 1);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy AES-256 R6 KDF and flate2 PDF loops are slow under Miri; covered by nextest"
    )]
    fn quick_mode_also_accepts_strong_owner_passphrase() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("a1b2c3".to_owned()),
            owner_passphrase: Some(Zeroizing::new("OwnerStrongPassphrase!".to_owned())),
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let encrypted = encrypt_pdf_bytes(&plain, &opts).expect("encrypt with strong owner");
        let unlocked = decrypt_pdf_bytes(
            &encrypted,
            &Zeroizing::new("OwnerStrongPassphrase!".to_owned()),
        )
        .expect("owner unlock");
        assert!(
            !inspect_encryption_status(&unlocked)
                .expect("inspect")
                .is_encrypted
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy AES-256 R6 KDF and flate2 PDF loops are slow under Miri; covered by nextest"
    )]
    fn rejects_already_encrypted_and_invalid_inputs() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("42Z0qM".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let encrypted = encrypt_pdf_bytes(&plain, &opts).expect("encrypt");

        assert!(matches!(
            encrypt_pdf_bytes(&encrypted, &opts),
            Err(CryptoError::AlreadyEncrypted)
        ));

        let bad_opts = EncryptOptions {
            user_passcode: Zeroizing::new("bad".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        assert!(matches!(
            encrypt_pdf_bytes(&plain, &bad_opts),
            Err(CryptoError::Passcode(PasscodeError::InvalidLength(3)))
        ));

        assert!(matches!(
            decrypt_pdf_bytes(&plain, &Zeroizing::new("42Z0qM".to_owned())),
            Err(CryptoError::MalformedPdf(_))
        ));

        assert!(matches!(
            inspect_encryption_status(b"not a pdf"),
            Err(CryptoError::MalformedPdf(_))
        ));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy R2/R3/R4 MD5/AES KDF and flate2 PDF loops are slow under Miri; covered by nextest"
    )]
    fn decrypts_legacy_r2_r3_r4_pdfs() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let base_doc = Document::load_mem(&plain).expect("load plain");

        let mut doc_v1 = base_doc.clone();
        let state_v1 = EncryptionState::try_from(EncryptionVersion::V1 {
            document: &doc_v1,
            owner_password: "owner",
            user_password: "user",
            permissions: Permissions::all(),
        })
        .expect("v1 state");
        doc_v1.encrypt(&state_v1).expect("v1 encrypt");
        let mut bytes_v1 = Vec::new();
        doc_v1.save_to(&mut bytes_v1).expect("v1 save");
        assert_eq!(
            inspect_encryption_status(&bytes_v1).expect("v1 info"),
            EncryptionInfo {
                is_encrypted: true,
                version: Some(1),
                revision: Some(2),
                key_length_bits: Some(40),
            }
        );
        let plaintext_v1 =
            decrypt_pdf_bytes(&bytes_v1, &Zeroizing::new("user".to_owned())).expect("v1 decrypt");
        assert!(
            !inspect_encryption_status(&plaintext_v1)
                .expect("v1 decrypted")
                .is_encrypted
        );

        let mut doc_v2 = base_doc.clone();
        let state_v2 = EncryptionState::try_from(EncryptionVersion::V2 {
            document: &doc_v2,
            owner_password: "owner",
            user_password: "user",
            key_length: 128,
            permissions: Permissions::all(),
        })
        .expect("v2 state");
        doc_v2.encrypt(&state_v2).expect("v2 encrypt");
        let mut bytes_v2 = Vec::new();
        doc_v2.save_to(&mut bytes_v2).expect("v2 save");
        assert_eq!(
            inspect_encryption_status(&bytes_v2).expect("v2 info"),
            EncryptionInfo {
                is_encrypted: true,
                version: Some(2),
                revision: Some(3),
                key_length_bits: Some(128),
            }
        );
        let plaintext_v2 =
            decrypt_pdf_bytes(&bytes_v2, &Zeroizing::new("user".to_owned())).expect("v2 decrypt");
        assert!(
            !inspect_encryption_status(&plaintext_v2)
                .expect("v2 decrypted")
                .is_encrypted
        );

        let mut doc_v4 = base_doc;
        let state_v4 = EncryptionState::try_from(EncryptionVersion::V4 {
            document: &doc_v4,
            encrypt_metadata: true,
            crypt_filters: BTreeMap::from([(
                b"StdCF".to_vec(),
                Arc::new(Aes128CryptFilter) as Arc<dyn CryptFilter>,
            )]),
            stream_filter: b"StdCF".to_vec(),
            string_filter: b"StdCF".to_vec(),
            owner_password: "owner",
            user_password: "user",
            permissions: Permissions::all(),
        })
        .expect("v4 state");
        doc_v4.encrypt(&state_v4).expect("v4 encrypt");
        let mut bytes_v4 = Vec::new();
        doc_v4.save_to(&mut bytes_v4).expect("v4 save");
        assert_eq!(
            inspect_encryption_status(&bytes_v4).expect("v4 info"),
            EncryptionInfo {
                is_encrypted: true,
                version: Some(4),
                revision: Some(4),
                key_length_bits: Some(128),
            }
        );
        let plaintext_v4 =
            decrypt_pdf_bytes(&bytes_v4, &Zeroizing::new("user".to_owned())).expect("v4 decrypt");
        assert!(
            !inspect_encryption_status(&plaintext_v4)
                .expect("v4 decrypted")
                .is_encrypted
        );
    }

    #[test]
    fn reports_unsupported_security_handler() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let mut doc = Document::load_mem(&plain).expect("load plain");
        let enc_id = doc.add_object(dictionary! {
            "Filter" => "CustomAcmeDRM",
            "V" => 99,
            "R" => 99,
        });
        doc.trailer.set("Encrypt", enc_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save custom encrypt");

        let info = inspect_encryption_status(&bytes).expect("inspect custom");
        assert!(info.is_encrypted);
        assert_eq!(info.version, Some(99));

        let res = decrypt_pdf_bytes(&bytes, &Zeroizing::new("secret".to_owned()));
        assert!(matches!(res, Err(CryptoError::UnsupportedEncryption(_))));
    }

    #[test]
    fn debug_redacts_secrets_and_permissions_convert_cleanly() {
        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("SuperSecret9".to_owned()),
            owner_passphrase: Some(Zeroizing::new("OwnerTopSecret!".to_owned())),
            mode: ProtectionMode::StrongPassphrase,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let debug_compact = format!("{opts:?}");
        let debug_pretty = format!("{opts:#?}");
        for text in [&debug_compact, &debug_pretty] {
            assert!(!text.contains("SuperSecret9"), "{text}");
            assert!(!text.contains("OwnerTopSecret!"), "{text}");
            assert!(text.contains("[REDACTED]"), "{text}");
        }

        let default_perms = PdfPermissions::default();
        let lopdf_default: Permissions = default_perms.into();
        assert!(lopdf_default.contains(Permissions::PRINTABLE));
        assert!(lopdf_default.contains(Permissions::COPYABLE_FOR_ACCESSIBILITY));
        assert!(!lopdf_default.contains(Permissions::MODIFIABLE));
        assert!(!lopdf_default.contains(Permissions::COPYABLE));
        assert!(!lopdf_default.contains(Permissions::ANNOTABLE));
        assert!(!lopdf_default.contains(Permissions::ASSEMBLABLE));
        assert!(!lopdf_default.contains(Permissions::PRINTABLE_IN_HIGH_QUALITY));

        let all_perms: Permissions = PdfPermissions::allow_all().into();
        assert!(all_perms.contains(Permissions::PRINTABLE));
        assert!(all_perms.contains(Permissions::MODIFIABLE));
        assert!(all_perms.contains(Permissions::COPYABLE));
        assert!(all_perms.contains(Permissions::ANNOTABLE));
        assert!(all_perms.contains(Permissions::FILLABLE));
        assert!(all_perms.contains(Permissions::ASSEMBLABLE));
        assert!(all_perms.contains(Permissions::PRINTABLE_IN_HIGH_QUALITY));
        assert!(all_perms.contains(Permissions::COPYABLE_FOR_ACCESSIBILITY));

        let restricted: Permissions = PdfPermissions::restricted().into();
        assert_eq!(restricted, Permissions::COPYABLE_FOR_ACCESSIBILITY);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "uses SystemTime and filesystem I/O unsupported under Miri isolation"
    )]
    fn encrypt_pdf_file_roundtrip() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kite_crypto_test_{nonce}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let input_path = dir.join("input.pdf");
        let output_path = dir.join("output.pdf");
        std::fs::write(&input_path, &plain).expect("write input");

        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("AbC123".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        encrypt_pdf_file(&input_path, &output_path, &opts).expect("encrypt file");

        let encrypted = std::fs::read(&output_path).expect("read encrypted output");
        assert!(
            inspect_encryption_status(&encrypted)
                .expect("inspect")
                .is_encrypted
        );
        let decrypted = decrypt_pdf_bytes(&encrypted, &Zeroizing::new("AbC123".to_owned()))
            .expect("decrypt file");
        assert!(
            !inspect_encryption_status(&decrypted)
                .expect("inspect decrypted")
                .is_encrypted
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "uses SystemTime and filesystem I/O unsupported under Miri isolation"
    )]
    fn encrypt_pdf_file_atomic_write_replaces_existing_and_cleans_temp_on_error() {
        let plain = build_sample_pdf(TrailerIdMode::WithId);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kite_crypto_atomic_test_{nonce}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let input_path = dir.join("input.pdf");
        let output_path = dir.join("output.pdf");
        std::fs::write(&input_path, &plain).expect("write input");
        std::fs::write(&output_path, b"stale plaintext bytes").expect("seed stale output");

        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("AbC123".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        encrypt_pdf_file(&input_path, &output_path, &opts).expect("atomic overwrite succeeds");

        let encrypted = std::fs::read(&output_path).expect("read encrypted output");
        assert!(
            inspect_encryption_status(&encrypted)
                .expect("inspect encrypted")
                .is_encrypted
        );

        let entries_after_ok: Vec<_> = std::fs::read_dir(&dir)
            .expect("read dir")
            .map(|entry| entry.expect("dir entry").file_name())
            .collect();
        assert_eq!(entries_after_ok.len(), 2, "no temp files should remain");

        let dir_target = dir.join("existing_dir_target");
        std::fs::create_dir_all(&dir_target).expect("create blocking directory");
        let err = encrypt_pdf_file(&input_path, &dir_target, &opts)
            .expect_err("renaming temp file onto an existing directory must fail");
        assert!(matches!(err, CryptoError::Io(_)));

        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(|entry| {
                let name = entry.ok()?.file_name();
                name.to_string_lossy().ends_with(".tmp").then_some(name)
            })
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "failed atomic write must remove temp file, found {leftover_tmps:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "uses SystemTime and filesystem I/O unsupported under Miri isolation"
    )]
    fn encrypt_pdf_file_rejects_oversized_input() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kite_crypto_oversize_test_{nonce}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let input_path = dir.join("oversized.pdf");
        let output_path = dir.join("output.pdf");

        let file = std::fs::File::create(&input_path).expect("create sparse file");
        file.set_len(MAX_CRYPTO_PDF_INPUT_BYTES + 1)
            .expect("set sparse length above 256 MiB");
        drop(file);

        let opts = EncryptOptions {
            user_passcode: Zeroizing::new("AbC123".to_owned()),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let err = encrypt_pdf_file(&input_path, &output_path, &opts)
            .expect_err("oversized PDF input must be rejected before fs::read");
        match err {
            CryptoError::Io(io_err) => {
                assert_eq!(io_err.kind(), std::io::ErrorKind::InvalidInput);
                assert!(io_err.to_string().contains("exceeding"));
            }
            other => panic!("expected CryptoError::Io(InvalidInput), got {other:?}"),
        }
        assert!(
            !output_path.exists(),
            "output file must not be created when input exceeds size limit"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
