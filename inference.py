from pathlib import Path
import pickle
import json
import random
import re
import numpy as np
import pandas as pd
import torch
from contextlib import nullcontext
from torch.amp import GradScaler
import math, time, gc
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 512
MAX_SPAN_LEN = 15
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
ACCUM_STEPS = 1
LR = 2e-5
EPOCHS = 3
SEED = 42
CHECKPOINT_DIR = Path("best_model")
VERTICALS = ("Goods", "Transport", "Realty", "Services")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
def amp_context():
    return torch.autocast("cuda", dtype=torch.float16) if DEVICE.type == "cuda" else nullcontext()
print("Устройство:", DEVICE, "| PyTorch:", torch.__version__)

def clean_span(text):
    text = text.strip()
    text = re.sub(r"^(за|до|максимум)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[?.,!]+$", "", text)
    return text.strip()

def format_dialogue(vertical, payload):
    messages = json.loads(payload)
    header = f"Категория: {vertical}\n"
    text_parts = [header]
    # 0 — служебный текст и продавец, 1, 2, ... — номер реплики покупателя
    char_turn_ids = [0] * len(header)

    buyer_turn = 0
    for msg in messages:
        is_seller = msg["side"]
        role = "Продавец: " if is_seller else "Покупатель: "
        msg_text = msg["text"]

        if not is_seller:
            buyer_turn += 1
            turn_id = buyer_turn
        else:
            turn_id = 0

        text_parts.append(role + msg_text + "\n")
        char_turn_ids.extend([0] * len(role))
        char_turn_ids.extend([turn_id] * len(msg_text))
        char_turn_ids.append(0)

    return "".join(text_parts), char_turn_ids

tokenizer = AutoTokenizer.from_pretrained("best_model", use_fast=True, do_lower_case=False)

class PriceDataset(Dataset):
    def __init__(self, df, is_train=False):
        self.samples = []
        self.skipped = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Токенизация", leave=False):
            full_text, char_turn_ids = format_dialogue(row["vertical"], row["payload"])
            enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)

            input_ids = enc["input_ids"]
            offsets = enc["offset_mapping"]

            # Оставляем конец диалога, если он длиннее 512 токенов
            max_body_tokens = MAX_LEN - 2
            if len(input_ids) > max_body_tokens:
                input_ids = input_ids[-max_body_tokens:]
                offsets = offsets[-max_body_tokens:]

            input_ids = [tokenizer.cls_token_id] + input_ids + [tokenizer.sep_token_id]
            offsets = [(0, 0)] + offsets + [(0, 0)]

            token_turn_ids = [0] * len(input_ids)
            for idx, (char_start, char_end) in enumerate(offsets):
                if char_end > char_start:
                    turns = set(char_turn_ids[char_start:char_end])
                    token_turn_ids[idx] = next(iter(turns)) if len(turns) == 1 else 0

            start_tok, end_tok = 0, 0
            if is_train and row["target"] != "NONE":
                target = row["target"]
                pos = full_text.rfind(target)
                while pos != -1:
                    end_pos = pos + len(target)
                    span_turns = set(char_turn_ids[pos:end_pos])
                    if len(span_turns) == 1 and 0 not in span_turns:
                        for idx, (c_start, c_end) in enumerate(offsets):
                            if c_start <= pos < c_end:
                                start_tok = idx
                            if c_start < end_pos <= c_end:
                                end_tok = idx
                        if 0 < start_tok <= end_tok and (end_tok - start_tok) < MAX_SPAN_LEN:
                            break
                        start_tok, end_tok = 0, 0
                    pos = full_text.rfind(target, 0, pos)

                if start_tok == 0:
                    self.skipped += 1
                    continue

            self.samples.append({
                "text": full_text,
                "input_ids": input_ids,
                "offsets": offsets,
                "token_turn_ids": token_turn_ids,
                "start": start_tok,
                "end": end_tok,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


_model = None
@torch.no_grad()
def infer_records(df):
    global _model
    if _model is None:
        _model = AutoModelForQuestionAnswering.from_pretrained("best_model").to(DEVICE).eval()
    ds = PriceDataset(df)
    order = sorted(range(len(ds)), key=lambda i: len(ds[i]["input_ids"]))
    records = [None] * len(ds)
    for b in tqdm(range(0, len(order), 8), desc="Логиты"):
        ids = order[b:b+8]
        samples = [ds[i] for i in ids]
        m = max(len(s["input_ids"]) for s in samples)
        inputs = {
            "input_ids": torch.tensor([s["input_ids"] + [tokenizer.pad_token_id] * (m-len(s["input_ids"])) for s in samples], device=DEVICE),
            "attention_mask": torch.tensor([[1] * len(s["input_ids"]) + [0] * (m-len(s["input_ids"])) for s in samples], device=DEVICE),
        }
        result = _model(**inputs)
        starts, ends = result.start_logits.cpu().numpy(), result.end_logits.cpu().numpy()
        for j, idx in enumerate(ids):
            sample = ds[idx]
            size = len(sample["input_ids"])
            records[idx] = (sample, starts[j, :size].copy(), ends[j, :size].copy())
        del result, inputs
        if DEVICE.type == "mps" and b % 160 == 0:
            torch.mps.empty_cache()
    return records

def raw_decode(records):
    spans, margins = [], []
    for sample, sl, el in records:
        turns, offsets = sample["token_turn_ids"], sample["offsets"]
        best, answer = -1e10, "NONE"
        for i in range(1, len(turns)-1):
            if not turns[i]:
                continue
            for j in range(i, min(i+15, len(turns)-1)):
                if turns[j] != turns[i]:
                    break
                score = float(sl[i] + el[j])
                span = clean_span(sample["text"][offsets[i][0]:offsets[j][1]])
                if span and score > best:
                    best, answer = score, span
        spans.append(answer)
        margins.append(best - float(sl[0]+el[0]))
    return np.array(spans), np.array(margins)
