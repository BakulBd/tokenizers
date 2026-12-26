// Appended to a temporary copy of unigram.rs to observe the private seed scores.
#[cfg(test)]
mod bengali_audit {
    use super::*;
    use std::{env, fmt::Write, fs, path::Path};
    use tk_encode::pipeline::Tokenize;

    fn counts(path: &Path) -> Vec<Sentence> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| {
                let (count, word) = line.split_once('\t').unwrap();
                (word.to_owned(), count.parse().unwrap())
            })
            .collect()
    }

    #[test]
    fn inspect_corpus() {
        let root = env::var_os("PROBE_DIR").unwrap();
        let dir = Path::new(&root);
        let train = counts(&dir.join("train.tsv"));
        let test = counts(&dir.join("test.tsv"));
        let trainer = UnigramTrainer::builder()
            .show_progress(false)
            .vocab_size(512)
            .unk_token(Some("<unk>".to_owned()))
            .build()
            .unwrap();
        assert_eq!(trainer.max_piece_length, 16);

        for scale in [1, 10, 30] {
            let scaled: Vec<Sentence> = train
                .iter()
                .map(|(word, n)| (word.clone(), n.checked_mul(scale).unwrap()))
                .collect();
            let mut scores = String::new();
            let mut seeds = trainer.make_seed_sentence_pieces(&scaled, &None);
            for (piece, score) in &seeds {
                writeln!(scores, "{score}\t{piece}").unwrap();
            }
            fs::write(dir.join(format!("seeds-{scale}")), scores).unwrap();

            // Isolate the first EM update before running the full training loop.
            seeds.insert(0, ("<UNK>".into(), f64::NAN));
            let initial = Unigram::from(seeds.clone(), Some(0), false).unwrap();
            let (_, _, expected) = trainer.run_e_step(&initial, &scaled);
            let retained = trainer.run_m_step(&seeds, &expected).len() - 1;
            fs::write(dir.join(format!("retained-{scale}")), retained.to_string()).unwrap();

            let mut model = Unigram::default();
            trainer.do_train(scaled, &mut model).unwrap();
            let vocab = model.vocab();
            assert_eq!(vocab.len(), 512);
            let mut scratch = model.init_scratch();
            let mut ids = Vec::new();
            let mut pieces = 0_u64;
            for (word, count) in &test {
                ids.clear();
                model.tokenize(word, &mut scratch, &mut ids).unwrap();
                let rebuilt: String = ids
                    .iter()
                    .map(|token| vocab[token.id() as usize].0.as_str())
                    .collect();
                assert_eq!(&rebuilt, word);
                pieces += ids.len() as u64 * u64::from(*count);
            }
            let names: Vec<_> = vocab.iter().map(|(piece, _)| piece.as_str()).collect();
            fs::write(dir.join(format!("vocab-{scale}")), names.join("\n")).unwrap();
            fs::write(dir.join(format!("pieces-{scale}")), pieces.to_string()).unwrap();
        }
    }
}
