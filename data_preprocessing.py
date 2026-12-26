"""Prepare BART text infilling pairs from one UTF-8 document per line."""
import argparse
import csv
import glob
import json
import math
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", required=True, help="UTF-8 text file or quoted glob")
    parser.add_argument("--output_name", default="bart_pretrain_data", help="output prefix for _bart.csv and _cache/")
    parser.add_argument("--mask_prob", default=0.15, type=float, help="probability of starting a mask span")
    parser.add_argument("--poisson_lam", default=3, type=float, help="mean mask length, zero inserts a mask")
    parser.add_argument("--worker", default=1, type=int, help="parallel processes, independent of output order")
    parser.add_argument("--seed", type=int, default=0, help="seed for per-record randomness")
    parser.add_argument("--no-shuffle", action="store_true", help="keep sentence order")
    mask = parser.add_mutually_exclusive_group()
    mask.add_argument("--mask-token", help="literal mask text, normally <mask>")
    mask.add_argument("--tokenizer_config", help="optional Transformers name or path to read a mask token from")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", type=int, metavar="N", help="print N JSON records without writing files")
    mode.add_argument("--csv-only", action="store_true", help="write pairs without the Hugging Face cache")
    args = parser.parse_args(argv)
    if not 0 <= args.mask_prob <= 1:
        parser.error("--mask_prob must be between 0 and 1")
    if not math.isfinite(args.poisson_lam) or args.poisson_lam < 0:
        parser.error("--poisson_lam must be finite and nonnegative")
    if args.worker < 1 or (args.preview is not None and args.preview < 1):
        parser.error("--worker and --preview must be positive")
    if args.mask_token is not None and not args.mask_token.strip():
        parser.error("--mask-token must be nonempty")
    return args


def read_texts(pattern):
    paths = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern))
    if not paths:
        raise ValueError(f"no input files match {pattern}")
    for path in paths:
        with open(path, encoding="utf-8-sig") as source:
            for line in source:
                text = line.rstrip("\r\n")
                if text.strip():
                    yield text


def span_length(rng, mean, remaining):
    # Count Poisson arrivals up to the end of the span. Capping at the
    # available tokens avoids a long loop even for very large means.
    length = 0
    while length < remaining and mean > 0:
        mean -= rng.expovariate(1)
        if mean >= 0:
            length += 1
    return length


def noisy(record, *, seed, mask, probability, mean, shuffle):
    index, target = record
    rng = random.Random(seed + index)
    text = target
    if shuffle:
        # Keep the punctuation with its sentence and preserve decimal points.
        sentences = re.split(r"(?<=[。！？!?])|(?<=\.)(?=\s)", target)
        sentences = [s for s in sentences if s]
        if len(sentences) > 1:
            gaps = [s[:len(s) - len(s.lstrip())] for s in sentences]
            rng.shuffle(sentences)
            text = "".join(gap + part.lstrip() for gap, part in zip(gaps, sentences))
    # Masking operates on words, individual CJK characters and punctuation.
    # Keep source gaps verbatim outside a replaced span.
    tokens = list(re.finditer(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?|[^\s]", text))
    parts = []
    cursor = i = 0
    while i < len(tokens):
        token = tokens[i]
        if rng.random() < probability:
            length = span_length(rng, mean, len(tokens) - i)
            parts.extend((text[cursor:token.start()], mask))
            if length:
                cursor = tokens[i + length - 1].end()
                i += length
                continue
            # Insertion consumes the original token once. Never sample the
            # inserted mask again.
            cursor = token.start()
        i += 1
    parts.append(text[cursor:])
    return {"input_sent": "".join(parts), "target_sent": target}


def create_pairs(lines, args, mask):
    transform = partial(noisy, seed=args.seed, mask=mask, probability=args.mask_prob,
                        mean=args.poisson_lam, shuffle=not args.no_shuffle)
    records = enumerate(lines)
    if args.worker == 1 or args.preview:
        yield from map(transform, records)
    else:
        with ProcessPoolExecutor(max_workers=args.worker) as pool:
            while batch := list(islice(records, 2048)):
                yield from pool.map(transform, batch, chunksize=32)


def cached_rows(path):
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, newline="", encoding="utf-8") as source:
        reader = csv.reader(source, strict=True)
        try:
            for number, row in enumerate(reader, 1):
                if len(row) != 2 or not all(field.strip() for field in row):
                    raise ValueError(f"CSV row {number}: expected nonempty input and target")
                noisy_text, target = row
                yield {"text": target, "input_sent": noisy_text, "target_sent": target}
        except csv.Error as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc


def prepare(args):
    lines = read_texts(args.data)
    first = next(lines, None)
    if first is None:
        raise ValueError("input contains no nonblank lines")
    lines = chain([first], lines)
    csv_path = Path(args.output_name + "_bart.csv")
    cache = Path(args.output_name + "_cache")
    if not args.preview:
        for path in ([csv_path] if args.csv_only else [csv_path, cache]):
            if path.exists() or path.is_symlink():
                raise ValueError(f"refusing to replace {path}, choose another --output_name")
    mask = args.mask_token or "<mask>"
    if args.tokenizer_config:
        from transformers import AutoTokenizer
        mask = AutoTokenizer.from_pretrained(args.tokenizer_config).mask_token
        if not mask:
            raise ValueError("tokenizer has no mask token. Use --mask-token instead")
    pairs = create_pairs(lines, args, mask)
    if args.preview:
        for record in islice(pairs, args.preview):
            print(json.dumps(record, ensure_ascii=False))
        return

    if not args.csv_only:
        try:
            from datasets import Dataset, DatasetDict
        except ImportError as exc:
            raise ValueError("install datasets for the cache, or use --csv-only") from exc
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=csv_path.parent) as directory:
        temp = Path(directory)
        with (temp / "pairs.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            for count, record in enumerate(pairs, 1):
                writer.writerow([record["input_sent"], record["target_sent"]])
        if not args.csv_only:
            dataset = Dataset.from_generator(cached_rows, gen_kwargs={"path": str(temp / "pairs.csv")},
                                             cache_dir=str(temp / "arrow"))
            DatasetDict({"data": dataset}).save_to_disk(str(temp / "cache"))
            (temp / "cache").rename(cache)
            print(f"Cache: {cache} (split: data)")
        (temp / "pairs.csv").rename(csv_path)
        print(f"Wrote {count} pairs to {csv_path} (seed={args.seed})")


def main(argv=None):
    try:
        prepare(parse_args(argv))
    except (ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Input error: {exc}") from exc


if __name__ == "__main__":
    main()
