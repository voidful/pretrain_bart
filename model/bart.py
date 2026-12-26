"""PyTorch Lightning BART denoising model."""
from functools import partial

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BartForConditionalGeneration


def dataset_collate(batch, tokenizer, max_length=512):
    kwargs = dict(return_tensors="pt", padding=True, truncation=True, max_length=max_length,
                  return_token_type_ids=False)
    inputs = tokenizer([row["input_sent"] for row in batch], **kwargs)
    targets = tokenizer(text_target=[row["target_sent"] for row in batch], **kwargs)
    inputs["labels"] = targets["input_ids"].masked_fill(targets["attention_mask"].eq(0), -100)
    return inputs


class DataModule(pl.LightningDataModule):
    def __init__(self, tokenizer_config, train_datalist, val_datalist, batch_size, max_length=512):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config)
        self.train_datalist = train_datalist
        self.val_datalist = val_datalist
        self.batch_size = batch_size
        self.max_length = max_length

    def _loader(self, rows, shuffle):
        return DataLoader(rows, batch_size=self.batch_size, shuffle=shuffle,
                          collate_fn=partial(dataset_collate, tokenizer=self.tokenizer,
                                             max_length=self.max_length))

    def train_dataloader(self):
        return self._loader(self.train_datalist, True)

    def val_dataloader(self):
        return self._loader(self.val_datalist, False)


class BARTDPTModel(pl.LightningModule):
    def __init__(self, model_config, tokenizer_config=None, lr=3e-4, batch_size=10):
        super().__init__()
        self.bart = BartForConditionalGeneration.from_pretrained(model_config)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config or model_config)
        if len(self.tokenizer) != self.bart.config.vocab_size:
            self.bart.resize_token_embeddings(len(self.tokenizer))
        self.config = model_config
        self.lr = lr
        self.batch_size = batch_size

    def forward(self, input_text):
        inputs = self.tokenizer(input_text, return_tensors="pt", padding=True, return_token_type_ids=False)
        return self.bart(**inputs.to(self.device))

    def training_step(self, batch, batch_idx):
        return self.bart(**batch).loss

    def validation_step(self, batch, batch_idx):
        loss = self.bart(**batch).loss
        self.log("dev_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True,
                 batch_size=batch["input_ids"].size(0))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr)
