# -*- coding: utf-8 -*-
import os, json, math, time, re
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)

BASE = r"C:\Users\apmak\AppData\Local\Temp\opencode"
DATA = os.path.join(BASE, "jokes_clean")
OUT = os.path.join(BASE, "rugpt_out")
os.makedirs(OUT, exist_ok=True)
MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"
MAX_LEN = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", device, flush=True)

ds = load_dataset("json", data_files={
    "train": os.path.join(DATA, "train.jsonl"),
    "validation": os.path.join(DATA, "val.jsonl"),
    "test": os.path.join(DATA, "test.jsonl"),
})
print(ds, flush=True)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def tokenize(ex):
    return tok(ex["text"], truncation=True, max_length=MAX_LEN, padding="max_length")

train_ds = ds["train"].map(tokenize, batched=True, remove_columns=["text"])
val_ds = ds["validation"].map(tokenize, batched=True, remove_columns=["text"])
test_ds = ds["test"].map(tokenize, batched=True, remove_columns=["text"])
train_ds.set_format(type="torch")
val_ds.set_format(type="torch")
test_ds.set_format(type="torch")

collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

def perplexity(model, dataset, batch_size=16):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collator)
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            n = int((batch["input_ids"] != tok.pad_token_id).sum().item())
            total_loss += float(out.loss.item()) * n
            total_tokens += n
    return math.exp(min(20, total_loss / max(1, total_tokens)))

def generate(model, prompt, max_new=60):
    model.eval()
    enc = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=True, temperature=0.9,
            top_k=50, top_p=0.9, repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    return text

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
print("model loaded", sum(p.numel() for p in model.parameters()), flush=True)

ppl_before = perplexity(model, test_ds)
print("ppl before", ppl_before, flush=True)

prompts = ["Приходит мужик в бар и говорит:", "Вовочка приходит в школу и",
           "Жена говорит мужу:", "Доктор, у меня"]
before_samples = [{"prompt": p, "text": generate(model, p)} for p in prompts]
for s in before_samples:
    print("BEFORE", s["prompt"], "->", s["text"][:160].replace("\n", " "), flush=True)

args = TrainingArguments(
    output_dir=os.path.join(OUT, "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    warmup_steps=100,
    weight_decay=0.01,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    fp16=True,
    report_to="none",
    dataloader_num_workers=0,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    processing_class=tok,
)
t0 = time.time()
trainer.train()
train_time = time.time() - t0
model.save_pretrained(os.path.join(OUT, "rugpt_finetuned"))
tok.save_pretrained(os.path.join(OUT, "rugpt_finetuned"))

ppl_after = perplexity(model, test_ds)
after_samples = [{"prompt": p, "text": generate(model, p)} for p in prompts]
for s in after_samples:
    print("AFTER", s["prompt"], "->", s["text"][:160].replace("\n", " "), flush=True)

result = {
    "model": MODEL_NAME,
    "parameters": int(sum(p.numel() for p in model.parameters())),
    "train_size": len(train_ds),
    "val_size": len(val_ds),
    "test_size": len(test_ds),
    "epochs": 3,
    "max_len": MAX_LEN,
    "batch_size": 8,
    "grad_accum": 2,
    "lr": 5e-5,
    "train_time_sec": round(train_time, 2),
    "ppl_before": float(ppl_before),
    "ppl_after": float(ppl_after),
    "before_samples": before_samples,
    "after_samples": after_samples,
}
with open(os.path.join(OUT, "finetune_results.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("DONE", json.dumps({k: v for k, v in result.items() if k not in ("before_samples", "after_samples")}, ensure_ascii=False), flush=True)
