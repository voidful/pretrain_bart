# BART text infilling

Prepare pairs of corrupted text and the original text, then continue training
a BART checkpoint on those pairs. Start in the repository root.

[Dependencies](requirements.txt) · [Tests](test) · [Training script](train.py)

## Try two lines offline

Python 3.11+ is enough for the preview and CSV export. These two commands use
the literal `<mask>` token and need no model, packages or network.

```sh
python data_preprocessing.py --data test/demo_file.txt --preview 2 --seed 7
python data_preprocessing.py --data test/demo_file.txt --csv-only --output_name run/demo --seed 7
```

The preview prints JSON Lines without writing output files. Its first record is

```json
{"input_sent": "Deep into that <mask>", "target_sent": "Deep into that darkness peering,"}
```

The export writes `run/demo_bart.csv`. Read it with a CSV reader, since a
sentence may contain commas or quotes. Each row has two columns in that order
and the file has no header. Use a new prefix for each run. Existing outputs
are protected against accidental replacement.

- Supply one document per line of UTF-8 text. A quoted glob such as
  `--data 'corpus/*.txt'` reads files in sorted order. Blank lines are skipped.
- `--mask_prob 0.15` controls the chance of starting a span at each available
  token. ASCII words and numbers form groups, while CJK characters and
  punctuation are individual tokens. This is a text-level approximation of
  BART noise. Model tokenization takes place later.
- Span lengths follow a Poisson distribution with mean `--poisson_lam 3`.
  A zero length inserts the mask before a token. For an identity check use
  `--mask_prob 0 --no-shuffle` to disable both noise and sentence permutation.
- `--seed 0` gives a reproducible order and mask pattern on the same Python
  version. Set `--worker 2` for parallel export. Preview uses one process.
- Use `--mask-token '[MASK]'` to supply different text. Alternatively,
  `--tokenizer_config` reads the mask token with Transformers. A remote name
  may download tokenizer files. Use a local directory to stay offline.

## Check the training split

Install `datasets==4.5.0` for these commands. Without `--csv-only`, the default
prefix `bart_pretrain_data` produces both a CSV and a Hugging Face DatasetDict
directory containing the split `data`.

```sh
python -m pip install datasets==4.5.0
python data_preprocessing.py --data test/demo_file.txt --seed 7
python train.py --data bart_pretrain_data_cache --check
python train.py --data bart_pretrain_data_bart.csv --check
```

Both checks load the pairs and print the same seeded 80/20 train/validation
counts. They may create local dataset caches. They need at least two pairs and
do not load model weights. Use `--data run/demo_bart.csv` to check the earlier
CSV-only export.

## Exercise one training batch

For a full environment, install the tested dependencies in a fresh Python 3.12
virtual environment. Choose the appropriate PyTorch build for your machine.

```sh
python -m pip install -r requirements.txt
python train.py --data bart_pretrain_data_cache --accelerator cpu --fast-dev-run
```

This downloads `facebook/bart-base` and its tokenizer on first use. To use a
local checkpoint and matching tokenizer pass `--model-config /path/to/bart`.
Only override `--tokenizer-config` with a compatible vocabulary and mask token.
Sequences are truncated to `--max-length` (default 512) or the model's position
limit, whichever is smaller. Padding in the targets is ignored in the loss.

Remove `--fast-dev-run` to train for one epoch and save Lightning checkpoints
under `bart_dpt/`. Set `--epochs`, `--batch-size`, `--devices` and
`--output-dir` as needed. The bundled text only exercises the pipeline.
Use a separate evaluation set to assess quality.

Run the preprocessing tests without installing dependencies with
`python -S -m unittest discover -s test -v`. See both scripts' `--help` for options.
