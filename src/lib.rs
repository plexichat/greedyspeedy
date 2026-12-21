//! Safe Rust bindings for the [`greedyspeedy`](https://github.com/plexichat/greedyspeedy)
//! C11 BPE tokenizer, detokenizer and trainer.
//!
//! The C sources are compiled into a static library by `build.rs` using the
//! `cc` crate.  The public API owns all C allocations and hides raw pointers;
//! the raw ABI remains available in [`sys`] for advanced callers.
//!
//! # Example
//!
//! ```
//! use greedyspeedy::{Dict, TokenizeOptions};
//!
//! # fn main() -> Result<(), greedyspeedy::Error> {
//! let dict = Dict::passthrough()?;
//! let tokens = dict.encode_u16(b"hello", TokenizeOptions::default())?;
//! assert_eq!(tokens.len(), 5);
//! let decoded = dict.decode_u16(&tokens, 0)?;
//! assert_eq!(decoded, b"hello");
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod sys;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use sys as ffi;

/// Maximum number of bytes in a decode expansion.
pub const MAX_DECODE_BYTES: u64 = ffi::GS_MAX_DECODE_BYTES as u64;
/// Maximum number of input bytes accepted by an encode call.
pub const MAX_ENCODE_BYTES: u64 = ffi::GS_MAX_ENCODE_BYTES as u64;
/// Number of base byte tokens every dictionary starts with.
pub const BASE_VOCAB: u16 = ffi::GS_BASE_VOCAB as u16;
/// Maximum total vocabulary size.
pub const MAX_VOCAB: u16 = ffi::GS_MAX_VOCAB as u16;
/// Extra output headroom required by slice decode APIs.
pub const DECODE_HEADROOM: usize = ffi::GS_DECODE_HEADROOM;

/// An error reported by the C library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    code: i32,
    message: String,
}

impl Error {
    /// Raw C error code (`GS_ERR_*`).
    pub fn code(&self) -> i32 {
        self.code
    }

    fn from_code(code: i32) -> Self {
        let message = last_error_message();
        Self {
            code,
            message: if message.is_empty() {
                format!("greedyspeedy error {code}")
            } else {
                message
            },
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: ffi::GS_ERR_INVALID,
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

fn last_error_message() -> String {
    // SAFETY: gs_last_error returns a thread-local NUL-terminated string that
    // stays valid until the next error on this thread.
    unsafe {
        let ptr = ffi::gs_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

fn check(code: c_int) -> Result<()> {
    if code == ffi::GS_OK {
        Ok(())
    } else {
        Err(Error::from_code(code))
    }
}

fn c_name(name: &str) -> Result<CString> {
    CString::new(name).map_err(|_| Error::invalid("dictionary name contains NUL"))
}

unsafe fn take_bytes(ptr: *mut u8, len: usize) -> Vec<u8> {
    if ptr.is_null() || len == 0 {
        unsafe { ffi::free(ptr as *mut c_void) };
        return Vec::new();
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
    unsafe { ffi::free(ptr as *mut c_void) };
    bytes
}

unsafe fn take_u16(ptr: *mut u16, len: usize) -> Vec<u16> {
    if ptr.is_null() || len == 0 {
        unsafe { ffi::free(ptr as *mut c_void) };
        return Vec::new();
    }
    let values = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
    unsafe { ffi::free(ptr as *mut c_void) };
    values
}

unsafe fn take_u32(ptr: *mut u32, len: usize) -> Vec<u32> {
    if ptr.is_null() || len == 0 {
        unsafe { ffi::free(ptr as *mut c_void) };
        return Vec::new();
    }
    let values = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
    unsafe { ffi::free(ptr as *mut c_void) };
    values
}

/// Merge rule priority order used by dictionaries and training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Merge {
    /// Merge priority (lower values are applied first).
    pub priority: u16,
    /// Left component token ID.
    pub token_a: u16,
    /// Right component token ID.
    pub token_b: u16,
    /// Resulting token ID.
    pub new_token: u16,
}

impl From<ffi::gs_merge> for Merge {
    fn from(m: ffi::gs_merge) -> Self {
        Self {
            priority: m.priority,
            token_a: m.token_a,
            token_b: m.token_b,
            new_token: m.new_token,
        }
    }
}

impl From<Merge> for ffi::gs_merge {
    fn from(m: Merge) -> Self {
        Self {
            priority: m.priority,
            token_a: m.token_a,
            token_b: m.token_b,
            new_token: m.new_token,
        }
    }
}

fn raw_merges(merges: &[Merge]) -> Vec<ffi::gs_merge> {
    merges.iter().copied().map(Into::into).collect()
}

/// Tokenisation strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strategy {
    /// Standard greedy BPE tokenisation.
    #[default]
    Greedy,
    /// Greedy with bounded backtracking.
    Backtrack,
    /// Minimal-token cover.
    Minimal,
    /// Frequency-weighted cover.
    Weighted,
    /// Context-aware cover.
    Context,
    /// Beam search cover.
    Beam,
}

impl Strategy {
    fn as_raw(self) -> c_int {
        match self {
            Self::Greedy => ffi::GS_STRATEGY_GREEDY,
            Self::Backtrack => ffi::GS_STRATEGY_BACKTRACK,
            Self::Minimal => ffi::GS_STRATEGY_MINIMAL,
            Self::Weighted => ffi::GS_STRATEGY_WEIGHTED,
            Self::Context => ffi::GS_STRATEGY_CONTEXT,
            Self::Beam => ffi::GS_STRATEGY_BEAM,
        }
    }
}

/// Options controlling tokenisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenizeOptions {
    /// Token-cover strategy.
    pub strategy: Strategy,
    /// Lookahead window (0 = disabled).
    pub lookahead: usize,
    /// Beam width (1 = single path).
    pub beam_width: usize,
}

impl Default for TokenizeOptions {
    fn default() -> Self {
        Self {
            strategy: Strategy::Greedy,
            lookahead: 0,
            beam_width: 1,
        }
    }
}

impl TokenizeOptions {
    fn as_raw(self) -> ffi::gs_tokenize_options {
        ffi::gs_tokenize_options {
            strategy: self.strategy.as_raw(),
            lookahead: self.lookahead,
            beam_width: self.beam_width,
        }
    }
}

/// Word pre-tokenisation rule for BPE training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pretokenizer {
    /// GPT-2 style splitting (letters/numbers/punctuation/whitespace).
    #[default]
    Gpt2,
    /// Split on ASCII whitespace only.
    Whitespace,
}

impl Pretokenizer {
    fn as_raw(self) -> c_int {
        match self {
            Self::Gpt2 => ffi::GS_PRETOK_GPT2,
            Self::Whitespace => ffi::GS_PRETOK_WHITESPACE,
        }
    }
}

/// Options for BPE training.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainOptions {
    /// Desired total vocabulary size including the 256 base byte tokens.
    pub vocab_size: u32,
    /// Stop when the best pair frequency falls below this value (minimum 2).
    pub min_pair_freq: u32,
    /// Sample budget in bytes (`0` = use all input).
    pub sample_bytes: u64,
    /// Maximum byte length of a merged token (0 = library default 4096).
    pub max_token_len: u32,
    /// Word pre-tokenisation rule.
    pub pretokenizer: Pretokenizer,
    /// Cap on unique words retained for pair counting (`0` = uncapped).
    pub max_words: usize,
    /// Held-out tail size in bytes (`0` = disabled).
    pub eval_heldout_bytes: u64,
}

impl TrainOptions {
    /// Options with the given vocabulary size and library defaults.
    pub fn new(vocab_size: u32) -> Self {
        Self {
            vocab_size,
            ..Self::default()
        }
    }
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            vocab_size: ffi::GS_BASE_VOCAB,
            min_pair_freq: 2,
            sample_bytes: 0,
            max_token_len: ffi::GS_MAX_MERGE_TOKEN_LEN,
            pretokenizer: Pretokenizer::Gpt2,
            max_words: 0,
            eval_heldout_bytes: 0,
        }
    }
}

impl TrainOptions {
    fn as_raw(&self) -> ffi::gs_train_options {
        ffi::gs_train_options {
            vocab_size: self.vocab_size,
            min_pair_freq: self.min_pair_freq,
            sample_bytes: self.sample_bytes,
            max_token_len: self.max_token_len,
            pretokenizer: self.pretokenizer.as_raw(),
            max_words: self.max_words,
            eval_heldout_bytes: self.eval_heldout_bytes,
        }
    }
}

/// Training statistics returned alongside merges or a dictionary.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrainStats {
    /// Input bytes consumed.
    pub bytes_in: u64,
    /// Unique words observed.
    pub words: u64,
    /// Merges produced.
    pub merges: u64,
    /// Held-out bytes, if evaluation was enabled.
    pub heldout_bytes: u64,
    /// Tokens produced on the held-out slice.
    pub heldout_tokens: u64,
    /// Bytes per token on the held-out slice.
    pub heldout_fertility: f64,
}

impl From<ffi::gs_train_stats> for TrainStats {
    fn from(s: ffi::gs_train_stats) -> Self {
        Self {
            bytes_in: s.bytes_in,
            words: s.words,
            merges: s.merges,
            heldout_bytes: s.heldout_bytes,
            heldout_tokens: s.heldout_tokens,
            heldout_fertility: s.heldout_fertility,
        }
    }
}

/// Output of [`train_bpe`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainResult {
    /// Learned merge table.
    pub merges: Vec<Merge>,
    /// Vocabulary size implied by the merges.
    pub vocab_size: u16,
}

/// Dictionary evaluation metrics from [`Dict::eval`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EvalResult {
    /// Held-out bytes evaluated.
    pub heldout_bytes: u64,
    /// Total tokens produced.
    pub tokens: u64,
    /// Bytes per token.
    pub fertility: f64,
    /// Number of cutoff entries populated.
    pub n_cutoffs: u32,
    /// Merge counts at each cutoff.
    pub cutoff_merges: [usize; 4],
    /// Match percentage at each cutoff.
    pub cutoff_match_pct: [f64; 4],
    /// Byte percentage at each cutoff.
    pub cutoff_byte_pct: [f64; 4],
}

impl From<ffi::gs_eval_result> for EvalResult {
    fn from(r: ffi::gs_eval_result) -> Self {
        Self {
            heldout_bytes: r.heldout_bytes,
            tokens: r.tokens,
            fertility: r.fertility,
            n_cutoffs: r.n_cutoffs,
            cutoff_merges: r.cutoff_merges,
            cutoff_match_pct: r.cutoff_match_pct,
            cutoff_byte_pct: r.cutoff_byte_pct,
        }
    }
}

fn manifest_ptr(manifest: Option<&[u8]>) -> (*const u8, usize) {
    match manifest {
        Some(m) if !m.is_empty() => (m.as_ptr(), m.len()),
        _ => (ptr::null(), 0),
    }
}

fn zdict_ptr(zdict: &[u8]) -> (*const u8, usize) {
    if zdict.is_empty() {
        (ptr::null(), 0)
    } else {
        (zdict.as_ptr(), zdict.len())
    }
}

/// An immutable BPE dictionary.  Safe to share across threads once created.
///
/// The underlying C dictionary synchronises its lazy caches; this wrapper
/// also serialises the one explicit mutation (`compile_ac`).
pub struct Dict {
    ptr: *mut ffi::gs_dict,
    ac_ready: AtomicBool,
    ac_lock: Mutex<()>,
}

// SAFETY: `gs_dict` is immutable after construction and its lazy caches are
// synchronised in C.  `ac_ready`/`ac_lock` serialise `gs_dict_compile_ac`.
unsafe impl Send for Dict {}
unsafe impl Sync for Dict {}

impl fmt::Debug for Dict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dict")
            .field("passthrough", &self.is_passthrough())
            .field("ac_compiled", &self.has_ac())
            .finish()
    }
}

impl Dict {
    fn from_raw(ptr: *mut ffi::gs_dict, ac_ready: bool) -> Self {
        Self {
            ptr,
            ac_ready: AtomicBool::new(ac_ready),
            ac_lock: Mutex::new(()),
        }
    }

    /// Construct the 256-token byte-passthrough dictionary.
    pub fn passthrough() -> Result<Self> {
        let mut out = ptr::null_mut();
        check(unsafe { ffi::gs_dict_passthrough(&mut out) })?;
        Ok(Self::from_raw(out, false))
    }

    /// Construct a dictionary from an explicit token table and merge rules.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tokens(
        name: &str,
        tokens: &[&[u8]],
        merges: &[Merge],
        zdict: &[u8],
        compile_ac: bool,
    ) -> Result<Self> {
        let cname = c_name(name)?;
        let slices: Vec<ffi::gs_bytes> = tokens
            .iter()
            .map(|t| ffi::gs_bytes {
                data: t.as_ptr(),
                len: t.len(),
            })
            .collect();
        let raw = raw_merges(merges);
        let (zptr, zlen) = zdict_ptr(zdict);
        let mut out = ptr::null_mut();
        let code = unsafe {
            if compile_ac {
                ffi::gs_dict_from_tokens(
                    cname.as_ptr(),
                    slices.as_ptr(),
                    slices.len() as u32,
                    raw.as_ptr(),
                    raw.len() as u32,
                    zptr,
                    zlen,
                    &mut out,
                )
            } else {
                ffi::gs_dict_from_tokens_no_ac(
                    cname.as_ptr(),
                    slices.as_ptr(),
                    slices.len() as u32,
                    raw.as_ptr(),
                    raw.len() as u32,
                    zptr,
                    zlen,
                    &mut out,
                )
            }
        };
        check(code)?;
        Ok(Self::from_raw(out, compile_ac))
    }

    /// Construct a dictionary from merge rules, rebuilding tokens in C.
    pub fn merge_tokens_to_dict(
        name: &str,
        merges: &[Merge],
        manifest: Option<&[u8]>,
        zdict: &[u8],
    ) -> Result<Self> {
        self::merge_dict(name, merges, manifest, zdict, true)
    }

    /// Like [`Self::merge_tokens_to_dict`], deferring the AC automaton build.
    pub fn merge_tokens_to_dict_no_ac(
        name: &str,
        merges: &[Merge],
        manifest: Option<&[u8]>,
        zdict: &[u8],
    ) -> Result<Self> {
        self::merge_dict(name, merges, manifest, zdict, false)
    }

    /// Load a canonical in-memory `GSDC` dictionary with its AC compiled.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut out = ptr::null_mut();
        check(unsafe { ffi::gs_dict_from_bytes(data.as_ptr(), data.len(), &mut out) })?;
        Ok(Self::from_raw(out, true))
    }

    /// Load a canonical in-memory `GSDC` dictionary, deferring AC compilation.
    pub fn from_bytes_no_ac(data: &[u8]) -> Result<Self> {
        let mut out = ptr::null_mut();
        check(unsafe { ffi::gs_dict_from_bytes_no_ac(data.as_ptr(), data.len(), &mut out) })?;
        Ok(Self::from_raw(out, false))
    }

    /// Validate that this dictionary's tables are internally consistent.
    pub fn validate(&self) -> Result<()> {
        check(unsafe { ffi::gs_dict_validate(self.ptr) })
    }

    /// Whether the tokenisation automaton has been compiled.
    pub fn has_ac(&self) -> bool {
        self.ac_ready.load(Ordering::Acquire)
    }

    /// Compile the tokenisation automaton if it is not already present.
    /// The byte-passthrough dictionary uses a direct identity path and does
    /// not need an automaton.
    pub fn compile_ac(&self) -> Result<()> {
        if self.is_passthrough() || self.ac_ready.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.ac_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.ac_ready.load(Ordering::Acquire) {
            check(unsafe { ffi::gs_dict_compile_ac(self.ptr) })?;
            self.ac_ready.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// `true` for the byte-passthrough dictionary.
    pub fn is_passthrough(&self) -> bool {
        unsafe { ffi::gs_is_passthrough(self.ptr) != 0 }
    }

    /// Return the byte string for token `token`, if it exists.
    pub fn token_bytes(&self, token: u16) -> Option<&[u8]> {
        let mut len = 0usize;
        let ptr = unsafe { ffi::gs_token_bytes(self.ptr, token, &mut len) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(ptr, len) })
        }
    }

    /// Encode into 16-bit token IDs.
    pub fn encode_u16(&self, input: &[u8], options: TokenizeOptions) -> Result<Vec<u16>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        self.compile_ac()?;
        let opts = options.as_raw();
        let mut out: *mut u16 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_encode_u16_alloc(
                self.ptr,
                input.as_ptr(),
                input.len(),
                &opts,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_u16(out, len) })
    }

    /// Encode into 32-bit token IDs.
    pub fn encode_u32(&self, input: &[u8]) -> Result<Vec<u32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        self.compile_ac()?;
        let mut out: *mut u32 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_encode_u32_alloc(self.ptr, input.as_ptr(), input.len(), &mut out, &mut len)
        })?;
        Ok(unsafe { take_u32(out, len) })
    }

    /// Encode into a caller-provided buffer.
    ///
    /// # Safety
    /// `out` must be valid for writes of `out_cap` `u16` values.
    pub unsafe fn encode_u16_into_ptr(
        &self,
        input: &[u8],
        options: TokenizeOptions,
        out: *mut u16,
        out_cap: usize,
    ) -> Result<usize> {
        self.compile_ac()?;
        let opts = options.as_raw();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_encode_u16(
                self.ptr,
                input.as_ptr(),
                input.len(),
                &opts,
                out,
                out_cap,
                &mut len,
            )
        })?;
        Ok(len)
    }

    /// Tokenise independent chunks and return the concatenated tokens and
    /// per-chunk token counts.
    pub fn encode_u16_batched(
        &self,
        chunks: &[&[u8]],
        options: TokenizeOptions,
    ) -> Result<(Vec<u16>, Vec<usize>)> {
        if chunks.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.compile_ac()?;
        let total = chunks
            .iter()
            .try_fold(0usize, |acc, c| acc.checked_add(c.len()))
            .ok_or_else(|| Error::invalid("batched input length overflow"))?;
        let raw_chunks: Vec<ffi::gs_chunk> = chunks
            .iter()
            .map(|c| ffi::gs_chunk {
                data: c.as_ptr(),
                len: c.len(),
            })
            .collect();
        let mut out: Vec<u16> = Vec::with_capacity(total);
        let mut counts = vec![0usize; chunks.len()];
        let mut out_len = 0usize;
        let opts = options.as_raw();
        check(unsafe {
            ffi::gs_encode_u16_batched(
                self.ptr,
                raw_chunks.as_ptr(),
                raw_chunks.len(),
                &opts,
                out.as_mut_ptr(),
                total,
                &mut out_len,
                counts.as_mut_ptr(),
                counts.len(),
            )
        })?;
        unsafe { out.set_len(out_len.min(total)) };
        Ok((out, counts))
    }

    /// Fused encode + pack into the packed token-stream format.
    /// `mode_byte` is `0xff` for automatic mode selection.
    pub fn encode_pack_u16(
        &self,
        input: &[u8],
        options: TokenizeOptions,
        mode_byte: u8,
    ) -> Result<Vec<u8>> {
        self.compile_ac()?;
        let opts = options.as_raw();
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_encode_pack_u16(
                self.ptr,
                input.as_ptr(),
                input.len(),
                &opts,
                mode_byte,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// Decode 32-bit token IDs.  `expected_len <= 0` derives the length.
    pub fn decode_u32(&self, tokens: &[u32], expected_len: i64) -> Result<Vec<u8>> {
        if tokens.is_empty() {
            return if expected_len > 0 {
                Err(Error::invalid(format!(
                    "decoded output length 0 != expected {expected_len}"
                )))
            } else {
                Ok(Vec::new())
            };
        }
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_decode_tokens_u32(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                expected_len,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// Decode 16-bit token IDs.  `expected_len <= 0` derives the length.
    pub fn decode_u16(&self, tokens: &[u16], expected_len: i64) -> Result<Vec<u8>> {
        if tokens.is_empty() {
            return if expected_len > 0 {
                Err(Error::invalid(format!(
                    "decoded output length 0 != expected {expected_len}"
                )))
            } else {
                Ok(Vec::new())
            };
        }
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_decode_tokens(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                expected_len,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// Decode 16-bit tokens into a caller-provided buffer.
    pub fn decode_u16_into(
        &self,
        tokens: &[u16],
        dst: &mut [u8],
        expected_len: i64,
    ) -> Result<()> {
        check(unsafe {
            ffi::gs_decode_u16_into(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                dst.as_mut_ptr(),
                dst.len(),
                expected_len,
            )
        })
    }

    /// Decode a packed token stream into a newly allocated buffer.
    pub fn decode_packed(&self, packed: &[u8], expected_len: i64) -> Result<Vec<u8>> {
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_decode_packed(
                self.ptr,
                packed.as_ptr(),
                packed.len(),
                expected_len,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// Decode a packed token stream into a caller-provided buffer.
    /// `dst` must have at least `expected_len + DECODE_HEADROOM` bytes.
    pub fn decode_packed_into(
        &self,
        packed: &[u8],
        dst: &mut [u8],
        expected_len: usize,
    ) -> Result<()> {
        check(unsafe {
            ffi::gs_decode_packed_into(
                self.ptr,
                packed.as_ptr(),
                packed.len(),
                dst.as_mut_ptr(),
                dst.len(),
                expected_len,
            )
        })
    }

    /// Pack token IDs into the packed token-stream format (`0xff` = auto).
    pub fn pack_u16(&self, tokens: &[u16], mode_byte: u8) -> Result<Vec<u8>> {
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_pack_u16(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                mode_byte,
                &mut out,
                &mut len,
            )
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// Unpack a packed token stream into token IDs.
    pub fn unpack_u16(&self, packed: &[u8]) -> Result<Vec<u16>> {
        let mut out: *mut u16 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_unpack_u16(self.ptr, packed.as_ptr(), packed.len(), &mut out, &mut len)
        })?;
        Ok(unsafe { take_u16(out, len) })
    }

    /// Serialise the dictionary into canonical `GSDC` bytes with a trailing
    /// SHA-256.  With `manifest == None` the C library derives a default
    /// JSON manifest from the dictionary name.
    pub fn write(&self, manifest: Option<&[u8]>, zdict: &[u8]) -> Result<Vec<u8>> {
        let (mptr, mlen) = manifest_ptr(manifest);
        let (zptr, zlen) = zdict_ptr(zdict);
        let mut out: *mut u8 = ptr::null_mut();
        let mut len = 0usize;
        check(unsafe {
            ffi::gs_dict_write(self.ptr, mptr, mlen, zptr, zlen, &mut out, &mut len)
        })?;
        Ok(unsafe { take_bytes(out, len) })
    }

    /// SHA-256 identity of the dictionary's canonical serialisation.
    pub fn hash(&self) -> Result<[u8; 32]> {
        let mut out = [0u8; 32];
        check(unsafe { ffi::gs_dict_hash(self.ptr, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Tokens per byte on `sample`.
    pub fn score(&self, sample: &[u8]) -> Result<f64> {
        let value = unsafe { ffi::gs_dict_score(self.ptr, sample.as_ptr(), sample.len()) };
        if value.is_nan() {
            Err(Error::from_code(ffi::GS_ERR_INVALID))
        } else {
            Ok(value)
        }
    }

    /// Evaluate the dictionary on a held-out sample.
    pub fn eval(&self, heldout: &[u8]) -> Result<EvalResult> {
        self.compile_ac()?;
        let mut out = ffi::gs_eval_result::default();
        check(unsafe { ffi::gs_eval_dict(self.ptr, heldout.as_ptr(), heldout.len(), &mut out) })?;
        Ok(out.into())
    }

    /// Raw pointer for FFI interop; valid for the lifetime of this value.
    pub fn as_ptr(&self) -> *const ffi::gs_dict {
        self.ptr
    }
}

impl Drop for Dict {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::gs_dict_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

fn merge_dict(
    name: &str,
    merges: &[Merge],
    manifest: Option<&[u8]>,
    zdict: &[u8],
    compile_ac: bool,
) -> Result<Dict> {
    let cname = c_name(name)?;
    let raw = raw_merges(merges);
    let (mptr, mlen) = manifest_ptr(manifest);
    let (zptr, zlen) = zdict_ptr(zdict);
    let mut out = ptr::null_mut();
    let code = unsafe {
        if compile_ac {
            ffi::gs_merge_tokens_to_dict(
                cname.as_ptr(),
                raw.as_ptr(),
                raw.len() as u32,
                mptr,
                mlen,
                zptr,
                zlen,
                &mut out,
            )
        } else {
            ffi::gs_merge_tokens_to_dict_no_ac(
                cname.as_ptr(),
                raw.as_ptr(),
                raw.len() as u32,
                mptr,
                mlen,
                zptr,
                zlen,
                &mut out,
            )
        }
    };
    check(code)?;
    Ok(Dict::from_raw(out, compile_ac))
}

/// Train a BPE merge table on `input`.
pub fn train_bpe(input: &[u8], options: &TrainOptions) -> Result<(TrainResult, TrainStats)> {
    let raw_opts = options.as_raw();
    let mut result = ffi::gs_train_result::default();
    let mut stats = ffi::gs_train_stats::default();
    check(unsafe {
        ffi::gs_train_bpe(
            input.as_ptr(),
            input.len(),
            &raw_opts,
            &mut result,
            &mut stats,
        )
    })?;
    let merges = if result.merges.is_null() || result.merge_count == 0 {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(result.merges, result.merge_count as usize)
                .iter()
                .copied()
                .map(Into::into)
                .collect()
        }
    };
    let vocab_size = result.vocab_size;
    unsafe { ffi::gs_train_result_free(&mut result) };
    Ok((TrainResult { merges, vocab_size }, stats.into()))
}

/// Train a BPE dictionary directly from `input`.
pub fn train_bpe_to_dict(
    name: &str,
    input: &[u8],
    options: &TrainOptions,
) -> Result<(Dict, TrainStats)> {
    let cname = c_name(name)?;
    let raw_opts = options.as_raw();
    let mut out = ptr::null_mut();
    let mut stats = ffi::gs_train_stats::default();
    check(unsafe {
        ffi::gs_train_bpe_to_dict(
            cname.as_ptr(),
            input.as_ptr(),
            input.len(),
            &raw_opts,
            &mut out,
            &mut stats,
        )
    })?;
    Ok((Dict::from_raw(out, true), stats.into()))
}

/// Compute SHA-256 of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    unsafe { ffi::gs_sha256(data.as_ptr(), data.len(), out.as_mut_ptr()) };
    out
}

/// Return the last C error message for this thread.
pub fn last_error() -> String {
    last_error_message()
}

#[allow(dead_code)]
fn _assert_ffi_types(_: *mut c_char, _: *mut ffi::gs_dict) {}
