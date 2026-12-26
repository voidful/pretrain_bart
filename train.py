"""Check or train on BART pairs produced by data_preprocessing.py."""
import argparse
import hashlib
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("bart_pretrain_data_cache"),
                        help="DatasetDict directory or headerless two-column CSV")
    parser.add_argument("--check", action="store_true", help="inspect the split without loading a model")
    parser.add_argument("--model-config", default="facebook/bart-base", help="BART checkpoint or local directory")
    parser.add_argument("--tokenizer-config", help="defaults to the model checkpoint")
    parser.add_argument("--output-dir", default="bart_dpt", help="Lightning checkpoint directory")
    parser.add_argument("--seed", type=int, default=0, help="dataset split and training seed")
    parser.add_argument("--batch-size", type=int, default=2, help="examples per batch")
    parser.add_argument("--max-length", type=int, default=512, help="maximum source and target token counts")
    parser.add_argument("--epochs", type=int, default=1, help="maximum training epochs")
    parser.add_argument("--accelerator", default="auto", choices=("auto", "cpu", "gpu", "mps"))
    parser.add_argument("--devices", type=int, default=1, help="devices to use")
    parser.add_argument("--fast-dev-run", action="store_true", help="one train and validation batch without saving")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("use a seed between 0 and 4294967295")
    if min(args.batch_size, args.epochs, args.devices) < 1 or args.max_length < 2:
        parser.error("use positive counts and --max-length >= 2")
    if not args.data.exists():
        parser.error(f"missing {args.data}. Run data_preprocessing.py first")
    return args


def load_pairs(path, seed):
    from datasets import Dataset, DatasetDict, load_from_disk
    if path.is_dir():
        data = load_from_disk(str(path))
        if isinstance(data, DatasetDict):
            if "data" not in data:
                raise ValueError("expected a DatasetDict with a 'data' split")
            data = data["data"]
    else:
        from data_preprocessing import cached_rows
        from datasets.exceptions import DatasetGenerationError
        # Replacing pairs at the same path must invalidate the Arrow cache.
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if not path.stat().st_size:
            raise ValueError("empty pairs CSV")
        try:
            data = Dataset.from_generator(cached_rows, gen_kwargs={"path": str(path.resolve())},
                                          fingerprint="bart-pairs-v1-" + digest)
        except DatasetGenerationError as exc:
            raise ValueError(str(exc.__cause__ or exc)) from exc
    if not {"input_sent", "target_sent"} <= set(data.column_names):
        raise ValueError("expected input_sent and target_sent columns")
    if len(data) < 2:
        raise ValueError("at least two pairs are required for a train/validation split")
    return data.train_test_split(test_size=0.2, seed=seed)


def main(argv=None):
    args = parse_args(argv)
    try:
        split = load_pairs(args.data, args.seed)
    except (ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Could not load training pairs: {exc}") from exc
    print(f"Train: {len(split['train'])}, validation: {len(split['test'])}, seed: {args.seed}")
    if args.check:
        return

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from model.bart import BARTDPTModel, DataModule

    pl.seed_everything(args.seed, workers=True)
    tokenizer = args.tokenizer_config or args.model_config
    model = BARTDPTModel(args.model_config, tokenizer, batch_size=args.batch_size)
    limit = min(args.max_length, model.bart.config.max_position_embeddings)
    dm = DataModule(tokenizer, split["train"], split["test"], args.batch_size, max_length=limit)
    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=args.devices, max_epochs=args.epochs,
        default_root_dir=args.output_dir, logger=False, fast_dev_run=args.fast_dev_run,
        callbacks=[EarlyStopping(monitor="dev_loss"), ModelCheckpoint(
            monitor="dev_loss", filename="{epoch}-{dev_loss:.2f}", save_last=True)],
    )
    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
