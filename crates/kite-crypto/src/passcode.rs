//! Passcode and passphrase validation policies for `KitePDF`.
//!
//! Supports two protection modes:
//! - [`ProtectionMode::QuickPermutation6`]: any permutation of 3 ASCII letters
//!   and 3 ASCII digits (`6` ASCII bytes total).
//! - [`ProtectionMode::StrongPassphrase`]: arbitrary UTF-8 passphrases of
//!   `10..=128` Unicode scalar values.

use subtle::ConstantTimeEq;
use thiserror::Error;
use zeroize::Zeroizing;

/// Required length of a quick 6-character permutation passcode.
const QUICK_PASSCODE_LEN: usize = 6;
/// Required number of ASCII letters in quick 6-character mode.
const QUICK_REQUIRED_LETTERS: usize = 3;
/// Required number of ASCII digits in quick 6-character mode.
const QUICK_REQUIRED_DIGITS: usize = 3;
/// Minimum Unicode scalar value count for strong passphrase mode.
const STRONG_MIN_LEN: usize = 10;
/// Maximum Unicode scalar value count for strong passphrase mode.
const STRONG_MAX_LEN: usize = 128;

/// Passcode policy selected when protecting a PDF document.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtectionMode {
    /// Quick 6-character mode: any permutation of 3 ASCII letters and 3 ASCII digits.
    QuickPermutation6,
    /// Optional high-entropy UTF-8 passphrase (`10..=128` characters).
    StrongPassphrase,
}

/// Errors returned when validating a candidate passcode or passphrase.
#[non_exhaustive]
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PasscodeError {
    /// Quick passcode did not have exactly 6 ASCII characters.
    #[error("quick passcode must be exactly 6 characters (got {0})")]
    InvalidLength(usize),
    /// Quick passcode contained non-ASCII characters, whitespace, or symbols.
    #[error("quick passcode may only contain ASCII letters and digits")]
    InvalidCharacter,
    /// Quick passcode did not contain exactly 3 ASCII letters and 3 ASCII digits.
    #[error(
        "quick passcode must contain exactly 3 letters and 3 digits \
         (got {letters} letters, {digits} digits)"
    )]
    InvalidComposition {
        /// Number of ASCII letters observed.
        letters: usize,
        /// Number of ASCII digits observed.
        digits: usize,
    },
    /// Strong passphrase was outside the `10..=128` character range.
    #[error("strong passphrase must be between 10 and 128 characters (got {0})")]
    InvalidPassphraseLength(usize),
}

/// Real-time validation progress for UI passcode indicators.
///
/// Computed without mutating, storing, or logging the secret input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PasscodeProgress {
    /// Total character count observed in the input.
    pub length: usize,
    /// Number of ASCII alphabetic characters (`A-Z`, `a-z`) observed.
    pub letters: usize,
    /// Number of ASCII digit characters (`0-9`) observed.
    pub digits: usize,
    /// Number of characters disallowed by the active [`ProtectionMode`].
    pub invalid_chars: usize,
    /// Additional ASCII letters still required (`0` when met or not applicable).
    pub remaining_letters: usize,
    /// Additional ASCII digits still required (`0` when met or not applicable).
    pub remaining_digits: usize,
    /// Whether the current input satisfies the active [`ProtectionMode`].
    pub is_valid: bool,
}

/// Computes real-time validation progress for UI feedback without mutating or logging secrets.
pub fn live_validation_status(raw: &str, mode: ProtectionMode) -> PasscodeProgress {
    let mut length = 0usize;
    let mut letters = 0usize;
    let mut digits = 0usize;
    let mut invalid_chars = 0usize;

    for ch in raw.chars() {
        length += 1;
        if ch.is_ascii_alphabetic() {
            letters += 1;
        } else if ch.is_ascii_digit() {
            digits += 1;
        } else if matches!(mode, ProtectionMode::QuickPermutation6) {
            invalid_chars += 1;
        }
    }

    match mode {
        ProtectionMode::QuickPermutation6 => PasscodeProgress {
            length,
            letters,
            digits,
            invalid_chars,
            remaining_letters: QUICK_REQUIRED_LETTERS.saturating_sub(letters),
            remaining_digits: QUICK_REQUIRED_DIGITS.saturating_sub(digits),
            is_valid: invalid_chars == 0
                && length == QUICK_PASSCODE_LEN
                && letters == QUICK_REQUIRED_LETTERS
                && digits == QUICK_REQUIRED_DIGITS,
        },
        ProtectionMode::StrongPassphrase => PasscodeProgress {
            length,
            letters,
            digits,
            invalid_chars: 0,
            remaining_letters: 0,
            remaining_digits: 0,
            is_valid: (STRONG_MIN_LEN..=STRONG_MAX_LEN).contains(&length),
        },
    }
}

/// Validates a candidate secret against `mode` and wraps it in [`Zeroizing<String>`].
///
/// The returned wrapper scrubs the heap-allocated secret bytes automatically on drop.
///
/// # Errors
///
/// Returns [`PasscodeError`] if `raw` violates the selected [`ProtectionMode`]:
/// - [`PasscodeError::InvalidCharacter`] when [`ProtectionMode::QuickPermutation6`]
///   receives non-ASCII characters, whitespace, or punctuation.
/// - [`PasscodeError::InvalidLength`] when [`ProtectionMode::QuickPermutation6`]
///   receives an ASCII string whose byte length is not `6`.
/// - [`PasscodeError::InvalidComposition`] when [`ProtectionMode::QuickPermutation6`]
///   does not contain exactly `3` ASCII letters and `3` ASCII digits.
/// - [`PasscodeError::InvalidPassphraseLength`] when [`ProtectionMode::StrongPassphrase`]
///   receives fewer than `10` or more than `128` characters.
pub fn validate_and_wrap(
    raw: &str,
    mode: ProtectionMode,
) -> Result<Zeroizing<String>, PasscodeError> {
    match mode {
        ProtectionMode::QuickPermutation6 => {
            if !raw.is_ascii() {
                return Err(PasscodeError::InvalidCharacter);
            }
            let bytes = raw.as_bytes();
            if bytes.len() != QUICK_PASSCODE_LEN {
                return Err(PasscodeError::InvalidLength(bytes.len()));
            }
            let mut letters = 0usize;
            let mut digits = 0usize;
            for &byte in bytes {
                if byte.is_ascii_alphabetic() {
                    letters += 1;
                } else if byte.is_ascii_digit() {
                    digits += 1;
                } else {
                    return Err(PasscodeError::InvalidCharacter);
                }
            }
            if letters != QUICK_REQUIRED_LETTERS || digits != QUICK_REQUIRED_DIGITS {
                return Err(PasscodeError::InvalidComposition { letters, digits });
            }
            Ok(Zeroizing::new(raw.to_owned()))
        }
        ProtectionMode::StrongPassphrase => {
            let count = raw.chars().count();
            if !(STRONG_MIN_LEN..=STRONG_MAX_LEN).contains(&count) {
                return Err(PasscodeError::InvalidPassphraseLength(count));
            }
            Ok(Zeroizing::new(raw.to_owned()))
        }
    }
}

/// Compares two secret byte slices in constant time using [`subtle::ConstantTimeEq`].
///
/// Returns `true` if and only if both slices have identical length and contents.
pub fn constant_time_eq_secret(lhs: &[u8], rhs: &[u8]) -> bool {
    bool::from(lhs.ct_eq(rhs))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use zeroize::Zeroize as _;

    use super::*;

    #[test]
    fn accepts_any_permutation_of_three_letters_and_three_digits() {
        for valid in [
            "a1b2c3", "9xK2m4", "AbC123", "123xyz", "42Z0qM", "Z9y8X7", "000AAA", "aaa000",
        ] {
            let wrapped = validate_and_wrap(valid, ProtectionMode::QuickPermutation6)
                .expect("valid 6-char permutation must succeed");
            assert_eq!(wrapped.as_str(), valid);
            let progress = live_validation_status(valid, ProtectionMode::QuickPermutation6);
            assert!(progress.is_valid);
            assert_eq!(progress.remaining_letters, 0);
            assert_eq!(progress.remaining_digits, 0);
            assert_eq!(progress.invalid_chars, 0);
        }
    }

    #[test]
    fn rejects_invalid_lengths_chars_and_counts() {
        assert_eq!(
            validate_and_wrap("", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidLength(0))
        );
        assert_eq!(
            validate_and_wrap("ab12", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidLength(4))
        );
        assert_eq!(
            validate_and_wrap("ab12cd3", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidLength(7))
        );
        assert_eq!(
            validate_and_wrap("abcd12", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidComposition {
                letters: 4,
                digits: 2,
            })
        );
        assert_eq!(
            validate_and_wrap("ab1234", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidComposition {
                letters: 2,
                digits: 4,
            })
        );
        assert_eq!(
            validate_and_wrap("a1b2c!", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidCharacter)
        );
        assert_eq!(
            validate_and_wrap("a1b2 c", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidCharacter)
        );
        assert_eq!(
            validate_and_wrap("a1b2ç3", ProtectionMode::QuickPermutation6),
            Err(PasscodeError::InvalidCharacter)
        );
    }

    #[test]
    fn strong_passphrase_enforces_unicode_char_bounds() {
        assert_eq!(
            validate_and_wrap("too-short", ProtectionMode::StrongPassphrase),
            Err(PasscodeError::InvalidPassphraseLength(9))
        );

        let min_valid = "0123456789";
        assert!(validate_and_wrap(min_valid, ProtectionMode::StrongPassphrase).is_ok());

        let utf8_valid = "KitePDF-üñîçødé-2026!";
        let wrapped = validate_and_wrap(utf8_valid, ProtectionMode::StrongPassphrase)
            .expect("UTF-8 passphrase within bounds must succeed");
        assert_eq!(wrapped.as_str(), utf8_valid);

        let max_valid = "a".repeat(128);
        assert!(validate_and_wrap(&max_valid, ProtectionMode::StrongPassphrase).is_ok());

        let too_long = "a".repeat(129);
        assert_eq!(
            validate_and_wrap(&too_long, ProtectionMode::StrongPassphrase),
            Err(PasscodeError::InvalidPassphraseLength(129))
        );
    }

    #[test]
    fn live_validation_tracks_partial_and_invalid_inputs() {
        let p0 = live_validation_status("", ProtectionMode::QuickPermutation6);
        assert_eq!(
            p0,
            PasscodeProgress {
                length: 0,
                letters: 0,
                digits: 0,
                invalid_chars: 0,
                remaining_letters: 3,
                remaining_digits: 3,
                is_valid: false,
            }
        );

        let p1 = live_validation_status("a1!", ProtectionMode::QuickPermutation6);
        assert_eq!(
            p1,
            PasscodeProgress {
                length: 3,
                letters: 1,
                digits: 1,
                invalid_chars: 1,
                remaining_letters: 2,
                remaining_digits: 2,
                is_valid: false,
            }
        );

        let p2 = live_validation_status("ab12cd", ProtectionMode::QuickPermutation6);
        assert_eq!(
            p2,
            PasscodeProgress {
                length: 6,
                letters: 4,
                digits: 2,
                invalid_chars: 0,
                remaining_letters: 0,
                remaining_digits: 1,
                is_valid: false,
            }
        );

        let p3 = live_validation_status("short", ProtectionMode::StrongPassphrase);
        assert!(!p3.is_valid);
        assert_eq!(p3.length, 5);
        assert_eq!(p3.invalid_chars, 0);

        let p4 = live_validation_status("long-enough!", ProtectionMode::StrongPassphrase);
        assert!(p4.is_valid);
        assert_eq!(p4.length, 12);
    }

    #[test]
    fn constant_time_eq_and_zeroize_scrub_behavior() {
        assert!(constant_time_eq_secret(b"9xK2m4", b"9xK2m4"));
        assert!(!constant_time_eq_secret(b"9xK2m4", b"9xK2m5"));
        assert!(!constant_time_eq_secret(b"9xK2m4", b"9xK2m"));

        let mut secret =
            validate_and_wrap("9xK2m4", ProtectionMode::QuickPermutation6).expect("valid");
        assert_eq!(secret.as_str(), "9xK2m4");
        secret.zeroize();
        assert!(secret.is_empty());
    }

    proptest! {
        #[test]
        #[cfg_attr(
            miri,
            ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
        )]
        fn prop_all_three_letter_three_digit_permutations_pass(
            l0 in prop::sample::select(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".to_vec()),
            l1 in prop::sample::select(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".to_vec()),
            l2 in prop::sample::select(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".to_vec()),
            d0 in prop::sample::select(b"0123456789".to_vec()),
            d1 in prop::sample::select(b"0123456789".to_vec()),
            d2 in prop::sample::select(b"0123456789".to_vec()),
            perm in Just(vec![0usize, 1, 2, 3, 4, 5]).prop_shuffle(),
        ) {
            let pool = [l0, l1, l2, d0, d1, d2];
            let candidate: String = perm.into_iter().map(|i| char::from(pool[i])).collect();
            let res = validate_and_wrap(&candidate, ProtectionMode::QuickPermutation6);
            prop_assert!(res.is_ok());
            prop_assert!(live_validation_status(&candidate, ProtectionMode::QuickPermutation6).is_valid);
        }
    }
}
