//! Raw C ABI declarations for `include/greedyspeedy.h`.
//!
//! Most callers should use the safe API at the crate root instead.  These
//! declarations are public so downstream crates can access newer C entry
//! points without waiting for a safe wrapper, but they carry the same
//! lifetime, buffer-size and thread-safety requirements as the C header.

#![allow(non_camel_case_types, missing_docs)]

use std::ffi::{c_char, c_int, c_void};

pub const GS_VERSION_MAJOR: u32 = 1;
pub const GS_VERSION_MINOR: u32 = 1;
pub const GS_VERSION_PATCH: u32 = 0;

pub const GS_OK: c_int = 0;
pub const GS_ERR_INVALID: c_int = -1;
pub const GS_ERR_NOMEM: c_int = -2;
pub const GS_ERR_UNSUPPORTED: c_int = -3;

pub const GS_BASE_VOCAB: u32 = 256;
pub const GS_MAX_VOCAB: u32 = 65535;
pub const GS_MAX_TOKEN_LEN: u32 = 65535;
pub const GS_MAX_DECODE_BYTES: u32 = 1 << 30;
pub const GS_MAX_ENCODE_BYTES: u32 = 1 << 30;
pub const GS_MAX_MERGE_TOKEN_LEN: u32 = 4096;
pub const GS_DECODE_HEADROOM: usize = 16;

pub const GS_STRATEGY_GREEDY: c_int = 0;
pub const GS_STRATEGY_BACKTRACK: c_int = 1;
pub const GS_STRATEGY_MINIMAL: c_int = 2;
pub const GS_STRATEGY_WEIGHTED: c_int = 3;
pub const GS_STRATEGY_CONTEXT: c_int = 4;
pub const GS_STRATEGY_BEAM: c_int = 5;

pub const GS_PRETOK_GPT2: c_int = 0;
pub const GS_PRETOK_WHITESPACE: c_int = 1;

/// Opaque handle.  The C header exposes the struct layout, but Rust callers
/// never access fields directly.
#[repr(C)]
pub struct gs_dict {
    _private: [u8; 0],
}

#[repr(C)]
pub struct gs_ac {
    _private: [u8; 0],
}

#[repr(C)]
pub struct gs_rank_slots {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct gs_bytes {
    pub data: *const u8,
    pub len: usize,
}

pub type gs_chunk = gs_bytes;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct gs_merge {
    pub priority: u16,
    pub token_a: u16,
    pub token_b: u16,
    pub new_token: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct gs_token_desc {
    pub inline4: [u8; 4],
    pub len_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct gs_tokenize_options {
    pub strategy: c_int,
    pub lookahead: usize,
    pub beam_width: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct gs_train_options {
    pub vocab_size: u32,
    pub min_pair_freq: u32,
    pub sample_bytes: u64,
    pub max_token_len: u32,
    pub pretokenizer: c_int,
    pub max_words: usize,
    pub eval_heldout_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct gs_train_result {
    pub merges: *mut gs_merge,
    pub merge_count: u32,
    pub vocab_size: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct gs_train_stats {
    pub bytes_in: u64,
    pub words: u64,
    pub merges: u64,
    pub heldout_bytes: u64,
    pub heldout_tokens: u64,
    pub heldout_fertility: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct gs_eval_result {
    pub heldout_bytes: u64,
    pub tokens: u64,
    pub fertility: f64,
    pub n_cutoffs: u32,
    pub cutoff_merges: [usize; 4],
    pub cutoff_match_pct: [f64; 4],
    pub cutoff_byte_pct: [f64; 4],
}

extern "C" {
    pub fn gs_last_error() -> *const c_char;
    pub fn gs_set_error(code: c_int, fmt: *const c_char, ...) -> c_int;

    pub fn gs_dict_passthrough(out: *mut *mut gs_dict) -> c_int;
    pub fn gs_dict_from_tokens(
        name: *const c_char,
        tokens: *const gs_bytes,
        vocab_size: u32,
        merges: *const gs_merge,
        merge_count: u32,
        zdict: *const u8,
        zdict_len: usize,
        out: *mut *mut gs_dict,
    ) -> c_int;
    pub fn gs_dict_from_tokens_no_ac(
        name: *const c_char,
        tokens: *const gs_bytes,
        vocab_size: u32,
        merges: *const gs_merge,
        merge_count: u32,
        zdict: *const u8,
        zdict_len: usize,
        out: *mut *mut gs_dict,
    ) -> c_int;
    pub fn gs_merge_tokens_to_dict(
        name: *const c_char,
        merges: *const gs_merge,
        merge_count: u32,
        manifest: *const u8,
        manifest_len: usize,
        zdict: *const u8,
        zdict_len: usize,
        out: *mut *mut gs_dict,
    ) -> c_int;
    pub fn gs_merge_tokens_to_dict_no_ac(
        name: *const c_char,
        merges: *const gs_merge,
        merge_count: u32,
        manifest: *const u8,
        manifest_len: usize,
        zdict: *const u8,
        zdict_len: usize,
        out: *mut *mut gs_dict,
    ) -> c_int;
    pub fn gs_dict_from_bytes(data: *const u8, len: usize, out: *mut *mut gs_dict) -> c_int;
    pub fn gs_dict_from_bytes_no_ac(
        data: *const u8,
        len: usize,
        out: *mut *mut gs_dict,
    ) -> c_int;
    pub fn gs_dict_validate(d: *const gs_dict) -> c_int;
    pub fn gs_dict_free(d: *mut gs_dict);
    pub fn gs_dict_compile_ac(d: *mut gs_dict) -> c_int;

    pub fn gs_dict_write(
        d: *const gs_dict,
        manifest: *const u8,
        manifest_len: usize,
        zdict: *const u8,
        zdict_len: usize,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_dict_hash(d: *const gs_dict, out: *mut u8) -> c_int;

    pub fn gs_dict_manifest_field_str(
        json: *const u8,
        len: usize,
        key: *const c_char,
        out: *mut c_char,
        out_cap: usize,
    ) -> c_int;
    pub fn gs_dict_manifest_field_u64(
        json: *const u8,
        len: usize,
        key: *const c_char,
        out: *mut u64,
    ) -> c_int;

    pub fn gs_token_bytes(d: *const gs_dict, token: u16, len_out: *mut usize) -> *const u8;
    pub fn gs_is_passthrough(d: *const gs_dict) -> c_int;
    pub fn gs_dict_score(d: *const gs_dict, sample: *const u8, len: usize) -> f64;

    pub fn gs_encode_u32(
        d: *const gs_dict,
        input: *const u8,
        len: usize,
        out: *mut u32,
        out_cap: usize,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_encode_u16(
        d: *const gs_dict,
        input: *const u8,
        len: usize,
        opts: *const gs_tokenize_options,
        out: *mut u16,
        out_cap: usize,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_encode_u16_alloc(
        d: *const gs_dict,
        input: *const u8,
        len: usize,
        opts: *const gs_tokenize_options,
        out: *mut *mut u16,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_encode_u32_alloc(
        d: *const gs_dict,
        input: *const u8,
        len: usize,
        out: *mut *mut u32,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_encode_pack_u16(
        d: *const gs_dict,
        input: *const u8,
        len: usize,
        opts: *const gs_tokenize_options,
        mode_byte: u8,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_encode_u16_batched(
        d: *const gs_dict,
        chunks: *const gs_chunk,
        n_chunks: usize,
        opts: *const gs_tokenize_options,
        out: *mut u16,
        out_cap: usize,
        out_len: *mut usize,
        counts: *mut usize,
        counts_cap: usize,
    ) -> c_int;

    pub fn gs_decode_tokens(
        d: *const gs_dict,
        tokens: *const u16,
        n_tokens: usize,
        expected_len: i64,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_decode_tokens_u32(
        d: *const gs_dict,
        tokens: *const u32,
        n_tokens: usize,
        expected_len: i64,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_decode_u16_into(
        d: *const gs_dict,
        tokens: *const u16,
        n_tokens: usize,
        dst: *mut u8,
        dst_cap: usize,
        expected_len: i64,
    ) -> c_int;
    pub fn gs_decode_packed(
        d: *const gs_dict,
        packed: *const u8,
        packed_len: usize,
        expected_len: i64,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_decode_packed_into(
        d: *const gs_dict,
        packed: *const u8,
        packed_len: usize,
        dst: *mut u8,
        dst_cap: usize,
        expected_len: usize,
    ) -> c_int;

    pub fn gs_pack_u16(
        d: *const gs_dict,
        tokens: *const u16,
        n_tokens: usize,
        mode_byte: u8,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> c_int;
    pub fn gs_unpack_u16(
        d: *const gs_dict,
        packed: *const u8,
        packed_len: usize,
        out: *mut *mut u16,
        out_len: *mut usize,
    ) -> c_int;

    pub fn gs_train_bpe(
        input: *const u8,
        input_len: usize,
        opts: *const gs_train_options,
        result: *mut gs_train_result,
        stats: *mut gs_train_stats,
    ) -> c_int;
    pub fn gs_train_bpe_to_dict(
        name: *const c_char,
        input: *const u8,
        input_len: usize,
        opts: *const gs_train_options,
        out: *mut *mut gs_dict,
        stats: *mut gs_train_stats,
    ) -> c_int;
    pub fn gs_eval_dict(
        d: *const gs_dict,
        heldout: *const u8,
        len: usize,
        out: *mut gs_eval_result,
    ) -> c_int;
    pub fn gs_train_result_free(r: *mut gs_train_result);

    pub fn gs_sha256(data: *const u8, len: usize, out: *mut u8);

    pub fn gs_build_ac(d: *mut gs_dict, hot_states_override: u32) -> c_int;

    pub fn free(ptr: *mut c_void);
}
