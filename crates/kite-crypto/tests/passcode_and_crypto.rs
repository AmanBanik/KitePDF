//! Property, Miri-safe, and `PDFium` AES-256 R6 interop tests for `kite-crypto`.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use kite_crypto::{
    constant_time_eq_secret, decrypt_pdf_bytes, encrypt_pdf_bytes, inspect_encryption_status,
    live_validation_status, validate_and_wrap, CryptoError, EncryptOptions, PasscodeError,
    PdfPermissions, ProtectionMode,
};
use kite_pdf_engine::{
    CacheConfig, EngineError, PdfEngine, PdfEngineConfig, RenderPreset, RenderRequest, TileKey,
    TilePriority,
};
use lopdf::content::{Content, Operation};
use lopdf::{dictionary, Document, Object, Stream};
use proptest::prelude::{
    any, prop, prop_assert, prop_assert_eq, prop_assert_ne, prop_oneof, proptest, Just,
    ProptestConfig, Strategy,
};
use zeroize::{Zeroize as _, Zeroizing};

const ASCII_LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const ASCII_DIGITS: &[u8] = b"0123456789";
const ASCII_SYMBOLS: &[u8] = b"!@#$%^&*()-_=+ []{};:'\",.<>/?\\|`~";

fn arb_exact_quick_permutation() -> impl Strategy<Value = String> {
    (
        prop::sample::select(ASCII_LETTERS.to_vec()),
        prop::sample::select(ASCII_LETTERS.to_vec()),
        prop::sample::select(ASCII_LETTERS.to_vec()),
        prop::sample::select(ASCII_DIGITS.to_vec()),
        prop::sample::select(ASCII_DIGITS.to_vec()),
        prop::sample::select(ASCII_DIGITS.to_vec()),
        Just(vec![0usize, 1, 2, 3, 4, 5]).prop_shuffle(),
    )
        .prop_map(|(l0, l1, l2, d0, d1, d2, perm)| {
            let pool = [l0, l1, l2, d0, d1, d2];
            perm.into_iter().map(|i| char::from(pool[i])).collect()
        })
}

fn arb_six_char_mixed_ascii() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop_oneof![
            prop::sample::select(ASCII_LETTERS.to_vec()).prop_map(char::from),
            prop::sample::select(ASCII_DIGITS.to_vec()).prop_map(char::from),
            prop::sample::select(ASCII_SYMBOLS.to_vec()).prop_map(char::from),
        ],
        6..=6,
    )
    .prop_map(|chars| chars.into_iter().collect())
}

fn arb_passcode_candidate() -> impl Strategy<Value = String> {
    prop_oneof![
        3 => arb_exact_quick_permutation(),
        2 => arb_six_char_mixed_ascii(),
        2 => "[a-zA-Z0-9!@# ]{0,16}",
        2 => any::<String>(),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 10_000,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_10k_permutation_validator_and_live_status_agree(
        candidate in arb_passcode_candidate(),
    ) {
        let quick_res = validate_and_wrap(&candidate, ProtectionMode::QuickPermutation6);
        let quick_status = live_validation_status(&candidate, ProtectionMode::QuickPermutation6);

        prop_assert_eq!(
            quick_res.is_ok(),
            quick_status.is_valid,
            "QuickPermutation6 validator and live status disagreed for {:?}",
            candidate
        );
        prop_assert_eq!(
            quick_status.length,
            candidate.chars().count(),
            "live status char length mismatch"
        );

        match quick_res {
            Ok(wrapped) => {
                prop_assert_eq!(wrapped.as_str(), candidate.as_str());
                prop_assert!(candidate.is_ascii(), "valid quick passcode must be ASCII");
                prop_assert_eq!(quick_status.length, 6);
                prop_assert_eq!(quick_status.letters, 3);
                prop_assert_eq!(quick_status.digits, 3);
                prop_assert_eq!(quick_status.invalid_chars, 0);
                prop_assert_eq!(quick_status.remaining_letters, 0);
                prop_assert_eq!(quick_status.remaining_digits, 0);
            }
            Err(PasscodeError::InvalidCharacter) => {
                prop_assert!(!quick_status.is_valid);
                prop_assert!(
                    !candidate.is_ascii() || quick_status.invalid_chars > 0,
                    "InvalidCharacter must correspond to non-ASCII or invalid_chars > 0"
                );
            }
            Err(PasscodeError::InvalidLength(len)) => {
                prop_assert!(!quick_status.is_valid);
                prop_assert!(candidate.is_ascii());
                prop_assert_ne!(len, 6);
                prop_assert_eq!(quick_status.length, len);
            }
            Err(PasscodeError::InvalidComposition { letters, digits }) => {
                prop_assert!(!quick_status.is_valid);
                prop_assert!(candidate.is_ascii());
                prop_assert_eq!(quick_status.length, 6);
                prop_assert_eq!(quick_status.invalid_chars, 0);
                prop_assert_eq!(quick_status.letters, letters);
                prop_assert_eq!(quick_status.digits, digits);
                prop_assert_eq!(letters + digits, 6);
                prop_assert!(letters != 3 || digits != 3);
            }
            Err(other) => {
                prop_assert!(false, "unexpected QuickPermutation6 error: {other:?}");
            }
        }

        let strong_res = validate_and_wrap(&candidate, ProtectionMode::StrongPassphrase);
        let strong_status = live_validation_status(&candidate, ProtectionMode::StrongPassphrase);

        prop_assert_eq!(
            strong_res.is_ok(),
            strong_status.is_valid,
            "StrongPassphrase validator and live status disagreed for {:?}",
            candidate
        );
        prop_assert_eq!(strong_status.length, candidate.chars().count());
        prop_assert_eq!(strong_status.invalid_chars, 0);
    }
}

struct DeterministicRng(u64);

impl DeterministicRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(upper).unwrap_or(1)).unwrap_or(0)
    }
}

/// Pure-Rust Miri-safe stress test exercising passcode validation, live UI status,
/// constant-time secret comparison, `EncryptOptions` `Debug` redaction, and `Zeroizing` drop.
#[test]
fn miri_passcode_constant_time_and_zeroize() {
    let mut rng = DeterministicRng(0xA5A5_5A5A_F00D_CAFE);

    for step in 0..128usize {
        let mut pool = [
            ASCII_LETTERS[rng.next_usize(ASCII_LETTERS.len())],
            ASCII_LETTERS[rng.next_usize(ASCII_LETTERS.len())],
            ASCII_LETTERS[rng.next_usize(ASCII_LETTERS.len())],
            ASCII_DIGITS[rng.next_usize(ASCII_DIGITS.len())],
            ASCII_DIGITS[rng.next_usize(ASCII_DIGITS.len())],
            ASCII_DIGITS[rng.next_usize(ASCII_DIGITS.len())],
        ];
        // Fisher-Yates shuffle deterministically under Miri.
        for i in (1..pool.len()).rev() {
            let j = rng.next_usize(i + 1);
            pool.swap(i, j);
        }
        let valid: String = pool.into_iter().map(char::from).collect();

        let wrapped = validate_and_wrap(&valid, ProtectionMode::QuickPermutation6)
            .expect("generated 3-letter + 3-digit permutation must validate");
        let status = live_validation_status(&valid, ProtectionMode::QuickPermutation6);
        assert!(
            status.is_valid,
            "live status must agree on valid permutation"
        );
        assert_eq!(status.letters, 3, "expected 3 letters");
        assert_eq!(status.digits, 3, "expected 3 digits");
        assert_eq!(status.invalid_chars, 0, "expected 0 invalid chars");

        assert!(
            constant_time_eq_secret(wrapped.as_bytes(), valid.as_bytes()),
            "constant-time comparison must accept identical secret bytes"
        );

        let mut mutated = valid.into_bytes();
        let flip_idx = step % mutated.len();
        mutated[flip_idx] ^= 0x01;
        assert!(
            !constant_time_eq_secret(wrapped.as_bytes(), &mutated),
            "constant-time comparison must reject 1-bit mutated secret"
        );
        assert!(
            !constant_time_eq_secret(wrapped.as_bytes(), &mutated[..5]),
            "constant-time comparison must reject different slice lengths"
        );

        // Exercise explicit zeroize and automatic Zeroizing drop.
        let mut scrubbed = wrapped;
        scrubbed.zeroize();
        assert!(scrubbed.is_empty(), "zeroize must clear wrapped string");
    }

    // Verify invalid inputs agree between validator and live status.
    for bad in [
        "", "ab12", "ab12cd3", "abcd12", "1234ab", "9xK2m!", "9xK2 ç", "9xK2 m",
    ] {
        let res = validate_and_wrap(bad, ProtectionMode::QuickPermutation6);
        let status = live_validation_status(bad, ProtectionMode::QuickPermutation6);
        assert!(res.is_err(), "invalid passcode {bad:?} must fail");
        assert!(!status.is_valid, "live status must mark {bad:?} invalid");
    }

    // Verify EncryptOptions Debug output redacts both secrets and scrubs on drop.
    let opts = EncryptOptions {
        user_passcode: validate_and_wrap("9xK2m4", ProtectionMode::QuickPermutation6)
            .expect("valid passcode"),
        owner_passphrase: Some(
            validate_and_wrap(
                "KitePDF-Owner-Secret-2026!",
                ProtectionMode::StrongPassphrase,
            )
            .expect("valid strong owner passphrase"),
        ),
        mode: ProtectionMode::QuickPermutation6,
        permissions: PdfPermissions::default(),
        encrypt_metadata: true,
    };
    let debug_compact = format!("{opts:?}");
    let debug_pretty = format!("{opts:#?}");
    for formatted in [&debug_compact, &debug_pretty] {
        assert!(
            !formatted.contains("9xK2m4"),
            "Debug output leaked user_passcode: {formatted}"
        );
        assert!(
            !formatted.contains("KitePDF-Owner-Secret-2026!"),
            "Debug output leaked owner_passphrase: {formatted}"
        );
        assert!(
            formatted.contains("[REDACTED]"),
            "Debug output must show [REDACTED]: {formatted}"
        );
    }
    drop(opts);
}

fn build_interop_pdf() -> Vec<u8> {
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

    // Page size 600x800 pt.
    // Blue filled rectangle at x=100..250, y=500..650 (bottom-up PDF pts) -> top-down y=150..300.
    // Black text at (72, 720) -> top-down y~80. Both are inside tile (0, 0) at 100% zoom.
    let content = Content {
        operations: vec![
            Operation::new("rg", vec![0.05.into(), 0.38.into(), 0.95.into()]),
            Operation::new(
                "re",
                vec![100.0.into(), 500.0.into(), 150.0.into(), 150.0.into()],
            ),
            Operation::new("f", vec![]),
            Operation::new("BT", vec![]),
            Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
            Operation::new("Tf", vec!["F1".into(), 14.0.into()]),
            Operation::new("Td", vec![72.0.into(), 720.0.into()]),
            Operation::new(
                "Tj",
                vec![Object::string_literal("KitePDF AES-256 Interop")],
            ),
            Operation::new("ET", vec![]),
        ],
    };

    let content_id = doc.add_object(Stream::new(
        dictionary! {},
        content.encode().expect("encode PDF content stream"),
    ));
    let first_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => page_tree_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Resources" => resources_id,
        "Contents" => content_id,
    });
    doc.objects.insert(
        page_tree_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![first_page_id.into()],
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => page_tree_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).expect("save interop PDF");
    bytes
}

fn verify_encrypted_pdfium_access(engine: &PdfEngine, encrypted: &[u8], passcode: &str) {
    // 1. Missing password must fail with EncryptedDocument.
    assert!(
        matches!(
            engine.open_bytes(encrypted.to_vec(), None),
            Err(EngineError::EncryptedDocument)
        ),
        "opening AES-256 PDF without password must return EngineError::EncryptedDocument"
    );

    // 2. Wrong password must fail with EncryptedDocument.
    assert!(
        matches!(
            engine.open_bytes(encrypted.to_vec(), Some("wrong1")),
            Err(EngineError::EncryptedDocument)
        ),
        "opening AES-256 PDF with wrong password must return EngineError::EncryptedDocument"
    );

    // 3. Exact 6-char permutation passcode opens, extracts text, and renders non-white geometry.
    let (doc_id, meta, _metrics) = engine
        .open_bytes(encrypted.to_vec(), Some(passcode))
        .expect("opening AES-256 PDF with exact passcode must succeed");
    assert_eq!(meta.page_count, 1, "encrypted PDF must have 1 page");

    let chars = engine
        .extract_page_text(doc_id, 0)
        .expect("extract page 0 text from encrypted PDF");
    let extracted: String = chars.iter().map(|c| c.ch).collect();
    assert!(
        extracted.contains("KitePDF AES-256 Interop"),
        "expected extracted text to contain payload, got {extracted:?}"
    );

    let tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("tile (0, 0) renders from encrypted PDF");

    let non_white_pixels = tile
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] < 245 || px[1] < 245 || px[2] < 245)
        .count();
    assert!(
        non_white_pixels > 1_000,
        "expected rasterized geometry and text pixels, found only {non_white_pixels}"
    );

    // Check center of the blue rectangle at (150, 200) inside tile (0, 0).
    let pixel_offset = (200 * usize::try_from(tile.width()).expect("width fits usize") + 150) * 4;
    let rect_px = &tile.rgba()[pixel_offset..pixel_offset + 4];
    assert!(
        rect_px[2] > 200 && rect_px[0] < 40,
        "expected blue geometry pixel at (150, 200), got {rect_px:?}"
    );

    engine.close_document(doc_id).expect("close encrypted doc");
}

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn aes256_r6_pdfium_interop_roundtrip() {
    let plain_pdf = build_interop_pdf();
    let passcode = "9xK2m4";

    let opts = EncryptOptions {
        user_passcode: validate_and_wrap(passcode, ProtectionMode::QuickPermutation6)
            .expect("valid 6-char permutation passcode"),
        owner_passphrase: None,
        mode: ProtectionMode::QuickPermutation6,
        permissions: PdfPermissions::default(),
        encrypt_metadata: true,
    };
    let encrypted = encrypt_pdf_bytes(&plain_pdf, &opts).expect("AES-256 R6 encryption succeeds");

    let info = inspect_encryption_status(&encrypted).expect("inspect encrypted PDF");
    assert!(
        info.is_encrypted,
        "encrypted PDF must report is_encrypted=true"
    );
    assert_eq!(info.version, Some(5), "AES-256 V must be 5");
    assert_eq!(info.revision, Some(6), "AES-256 R must be 6");
    assert_eq!(
        info.key_length_bits,
        Some(256),
        "key length must be 256 bits"
    );

    let engine = PdfEngine::new(PdfEngineConfig {
        cache_config: CacheConfig::default(),
        pdfium_dir: None,
    })
    .expect("PDFium engine initializes");

    verify_encrypted_pdfium_access(&engine, &encrypted, passcode);

    // 4. Decrypt to plaintext and verify PDFium opens without any password.
    let wrong_decrypt = decrypt_pdf_bytes(&encrypted, &Zeroizing::new(String::from("wrong1")));
    assert!(
        matches!(wrong_decrypt, Err(CryptoError::WrongPassword)),
        "decrypt_pdf_bytes with wrong passcode must return CryptoError::WrongPassword"
    );

    let unlocked = decrypt_pdf_bytes(&encrypted, &Zeroizing::new(passcode.to_owned()))
        .expect("decrypt_pdf_bytes with exact passcode must succeed");
    assert!(
        !inspect_encryption_status(&unlocked)
            .expect("inspect unlocked")
            .is_encrypted,
        "unlocked PDF must no longer report encrypted"
    );

    let (unlocked_id, unlocked_meta, _) = engine
        .open_bytes(unlocked, None)
        .expect("PDFium must open unlocked PDF without password");
    assert_eq!(unlocked_meta.page_count, 1, "unlocked PDF must have 1 page");
    let unlocked_chars = engine
        .extract_page_text(unlocked_id, 0)
        .expect("extract text from unlocked PDF");
    let unlocked_text: String = unlocked_chars.iter().map(|c| c.ch).collect();
    assert!(
        unlocked_text.contains("KitePDF AES-256 Interop"),
        "unlocked PDF text mismatch: {unlocked_text:?}"
    );
    engine
        .close_document(unlocked_id)
        .expect("close unlocked doc");
}
