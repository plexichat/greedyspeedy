//! Integration tests for the safe Rust API over the C implementation.

use greedyspeedy::{Dict, Merge, Pretokenizer, Strategy, TokenizeOptions, TrainOptions};

fn sample_text() -> Vec<u8> {
    b"the quick brown fox jumps over the lazy dog. ".repeat(200)
}

#[test]
fn passthrough_round_trip_and_raw_validation() {
    let dict = Dict::passthrough().unwrap();
    assert!(dict.is_passthrough());
    let input = b"hello, greedyspeedy!";
    let tokens = dict.encode_u16(input, TokenizeOptions::default()).unwrap();
    assert_eq!(tokens, input.iter().map(|&b| b as u16).collect::<Vec<_>>());
    assert_eq!(dict.decode_u16(&tokens, input.len() as i64).unwrap(), input);
    assert_eq!(dict.decode_u32(&[300], -1).unwrap_err().code(), -1);
    assert_eq!(dict.encode_u32(input).unwrap(), tokens.iter().map(|&t| t as u32).collect::<Vec<_>>());
}

#[test]
fn train_encode_decode_and_pack_round_trip() {
    let input = sample_text();
    let opts = TrainOptions {
        vocab_size: 320,
        min_pair_freq: 2,
        sample_bytes: 0,
        max_token_len: 4096,
        pretokenizer: Pretokenizer::Gpt2,
        max_words: 0,
        eval_heldout_bytes: 0,
    };
    let (trained, stats) = greedyspeedy::train_bpe(&input, &opts).unwrap();
    assert_eq!(trained.vocab_size as usize, 256 + trained.merges.len());
    assert!(stats.merges > 0);
    let dict = Dict::merge_tokens_to_dict_no_ac("test-dict", &trained.merges, None, &[]).unwrap();
    assert!(!dict.has_ac());
    let tokens = dict.encode_u16(&input, TokenizeOptions::default()).unwrap();
    assert!(dict.has_ac());
    assert_eq!(dict.decode_u16(&tokens, input.len() as i64).unwrap(), input);

    let packed = dict.pack_u16(&tokens, 0xff).unwrap();
    assert_eq!(dict.unpack_u16(&packed).unwrap(), tokens);
    assert_eq!(dict.decode_packed(&packed, input.len() as i64).unwrap(), input);
    let mut dst = vec![0u8; input.len() + greedyspeedy::DECODE_HEADROOM];
    dict.decode_packed_into(&packed, &mut dst, input.len()).unwrap();
    assert_eq!(&dst[..input.len()], &input[..]);

    let packed_direct = dict
        .encode_pack_u16(&input, TokenizeOptions::default(), 0xff)
        .unwrap();
    assert_eq!(dict.decode_packed(&packed_direct, input.len() as i64).unwrap(), input);

    let (batch, counts) = dict
        .encode_u16_batched(&[&input[..100], b"", &input[100..250]], TokenizeOptions::default())
        .unwrap();
    let a = dict.encode_u16(&input[..100], TokenizeOptions::default()).unwrap();
    let c = dict.encode_u16(&input[100..250], TokenizeOptions::default()).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(&a);
    expected.extend_from_slice(&c);
    assert_eq!(batch, expected);
    assert_eq!(counts, vec![a.len(), 0, c.len()]);
}

#[test]
fn serialise_hash_and_reload() {
    let dict = Dict::merge_tokens_to_dict(
        "reload-test",
        &[Merge { priority: 0, token_a: b'a' as u16, token_b: b'b' as u16, new_token: 256 }],
        Some(b"{\"name\":\"reload-test\"}"),
        b"zdict-bytes",
    )
    .unwrap();
    let bytes = dict.write(None, b"zdict-bytes").unwrap();
    let loaded = Dict::from_bytes(&bytes).unwrap();
    let round_tripped = Dict::from_bytes(&loaded.write(None, b"zdict-bytes").unwrap()).unwrap();
    assert_eq!(loaded.hash().unwrap(), round_tripped.hash().unwrap());
    let input = b"abababab";
    let t1 = dict.encode_u16(input, TokenizeOptions::default()).unwrap();
    let t2 = loaded.encode_u16(input, TokenizeOptions::default()).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(dict.decode_u16(&t1, 0).unwrap(), input);
}

#[test]
fn strategies_and_eval_and_threads() {
    let input = sample_text();
    let (dict, _) = greedyspeedy::train_bpe_to_dict(
        "threaded",
        &input,
        &TrainOptions {
            vocab_size: 300,
            ..TrainOptions::default()
        },
    )
    .unwrap();
    for strategy in [
        Strategy::Greedy,
        Strategy::Backtrack,
        Strategy::Minimal,
        Strategy::Weighted,
        Strategy::Context,
        Strategy::Beam,
    ] {
        let opts = TokenizeOptions { strategy, lookahead: 4, beam_width: 2 };
        let tokens = dict.encode_u16(b"the quick brown fox", opts).unwrap();
        assert!(!tokens.is_empty());
    }
    let eval = dict.eval(&input[..1024]).unwrap();
    assert!(eval.fertility > 0.0);
    let dict = std::sync::Arc::new(dict);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let d = dict.clone();
            std::thread::spawn(move || {
                let toks = d.encode_u16(b"the quick brown fox jumps over the lazy dog", TokenizeOptions::default()).unwrap();
                d.decode_u16(&toks, 0).unwrap().len()
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), 43);
    }
    let digest = greedyspeedy::sha256(b"abc");
    assert_eq!(digest[0], 0xba);
}
