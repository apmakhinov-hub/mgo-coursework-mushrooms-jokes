# -*- coding: utf-8 -*-
"""Chapter 3: from-scratch joke generator (word-level LSTM / GRU) in PyTorch."""
import os, json, re, math, time, random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = r"C:\Users\apmak\AppData\Local\Temp\opencode\jokes_clean"
OUT = r"C:\Users\apmak\AppData\Local\Temp\opencode\jokes_out"
os.makedirs(OUT, exist_ok=True)

MAX_LEN = 80
MIN_FREQ = 2
MAX_VOCAB = 20000
BATCH = 64
EPOCHS = 30
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+|[0-9]+|[^\sА-Яа-яЁёA-Za-z0-9]")

def tokenize(text):
    return TOKEN_RE.findall(text.lower())

def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([,\.!?;:…\)\]\}»])", r"\1", text)
    text = re.sub(r"([\(\[\{«])\s+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text:
        text = text[0].upper() + text[1:]
    return text

def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line)["text"])
    return out

train_texts = read_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
val_texts = read_jsonl(os.path.join(DATA_DIR, "val.jsonl"))
test_texts = read_jsonl(os.path.join(DATA_DIR, "test.jsonl"))
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    MAX_LEN, EPOCHS, MAX_VOCAB = 32, 1, 2000
    train_texts, val_texts, test_texts = train_texts[:200], val_texts[:50], test_texts[:50]
print("texts:", len(train_texts), len(val_texts), len(test_texts), flush=True)

counter = Counter()
for t in train_texts:
    counter.update(tokenize(t))
vocab = [w for w, c in counter.most_common(MAX_VOCAB) if c >= MIN_FREQ]
itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + vocab
stoi = {w: i for i, w in enumerate(itos)}
PAD, UNK, BOS, EOS = 0, 1, 2, 3
VOCAB_SIZE = len(itos)
print("vocab:", VOCAB_SIZE, "tokens:", sum(counter.values()), flush=True)
with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump({"itos": itos, "max_len": MAX_LEN}, f, ensure_ascii=False)

def encode(text):
    ids = [BOS] + [stoi.get(w, UNK) for w in tokenize(text)] + [EOS]
    if len(ids) > MAX_LEN:
        ids = ids[:MAX_LEN - 1] + [EOS]
    return ids

class JokeDataset(Dataset):
    def __init__(self, texts):
        self.items = []
        for t in texts:
            ids = encode(t)
            x = ids[:-1]
            y = ids[1:]
            pad = MAX_LEN - 1 - len(x)
            if pad > 0:
                x = x + [PAD] * pad
                y = y + [PAD] * pad
            self.items.append((torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]

train_loader = DataLoader(JokeDataset(train_texts), batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(JokeDataset(val_texts), batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)
test_loader = DataLoader(JokeDataset(test_texts), batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

class RNNGenerator(nn.Module):
    def __init__(self, vocab_size, emb=256, hidden=512, layers=2, dropout=0.3, cell="lstm"):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(emb, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, vocab_size)
        self.cell = cell
    def forward(self, x):
        e = self.drop(self.embed(x))
        out, _ = self.rnn(e)
        logits = self.fc(self.drop(out))
        return logits

def run_epoch(model, loader, criterion, optimizer=None, clip=1.0):
    train = optimizer is not None
    model.train(train)
    total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if train:
            optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
        n = int((y != PAD).sum().item())
        total_loss += float(loss.item()) * n
        total_tokens += n
    return total_loss / max(1, total_tokens)

def evaluate(model, loader, criterion):
    return run_epoch(model, loader, criterion, optimizer=None)

def generate(model, prompt="", max_new=60, temperature=0.9, top_k=50, top_p=0.9, repetition_penalty=1.1):
    model.eval()
    ids = [BOS] + [stoi.get(w, UNK) for w in tokenize(prompt)]
    generated = []
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor(ids[-MAX_LEN:], dtype=torch.long, device=DEVICE).unsqueeze(0)
            logits = model(x)[0, -1, :].float()
            for tok in set(generated):
                if logits[tok] > 0:
                    logits[tok] /= repetition_penalty
                else:
                    logits[tok] *= repetition_penalty
            if temperature <= 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth = torch.topk(logits, k).values[-1]
                    logits[logits < kth] = -float("inf")
                probs = torch.softmax(logits, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    mask = cum > top_p
                    if mask.any():
                        cutoff = sorted_probs[mask][0]
                        probs[probs < cutoff] = 0
                    probs = probs / probs.sum()
                next_id = int(torch.multinomial(probs, 1).item())
            if next_id == EOS:
                break
            if next_id in (PAD, BOS, UNK):
                continue
            ids.append(next_id)
            generated.append(next_id)
    return detokenize([itos[i] for i in generated])

def plot_history(hist, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist["train_loss"], label="обучающая")
    axes[0].plot(hist["val_loss"], label="валидационная")
    axes[0].set_title("Кросс-энтропия")
    axes[0].set_xlabel("Эпоха"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(hist["train_ppl"], label="обучающая")
    axes[1].plot(hist["val_ppl"], label="валидационная")
    axes[1].set_title("Перплексия")
    axes[1].set_xlabel("Эпоха"); axes[1].set_ylabel("PPL")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle(f"Обучение {name.upper()}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"history_{name}.png"), dpi=200)
    plt.close(fig)

def train_model(cell):
    print("\n" + "=" * 60 + f"\n{cell.upper()}\n" + "=" * 60, flush=True)
    model = RNNGenerator(VOCAB_SIZE, cell=cell).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    best_val = float("inf")
    best_state = None
    patience = 0
    hist = {"train_loss": [], "val_loss": [], "train_ppl": [], "val_ppl": []}
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr_loss = run_epoch(model, train_loader, criterion, optimizer)
        va_loss = evaluate(model, val_loader, criterion)
        tr_ppl, va_ppl = math.exp(min(20, tr_loss)), math.exp(min(20, va_loss))
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss)
        hist["train_ppl"].append(tr_ppl); hist["val_ppl"].append(va_ppl)
        print(f"epoch {epoch:02d} train {tr_loss:.4f} ppl {tr_ppl:.2f} | val {va_loss:.4f} ppl {va_ppl:.2f}", flush=True)
        scheduler.step(va_loss)
        if va_loss < best_val - 1e-4:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 6:
                print("early stop", flush=True)
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    test_loss = evaluate(model, test_loader, criterion)
    test_ppl = math.exp(min(20, test_loss))
    torch.save({"state_dict": model.state_dict(), "vocab_size": VOCAB_SIZE,
                "cell": cell, "max_len": MAX_LEN}, os.path.join(OUT, f"model_{cell}.pt"))
    with open(os.path.join(OUT, f"history_{cell}.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    plot_history(hist, cell)
    row = {
        "model": cell.upper(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "epochs": len(hist["loss"] if "loss" in hist else hist["train_loss"]),
        "best_val_loss": float(best_val),
        "best_val_ppl": float(math.exp(min(20, best_val))),
        "test_loss": float(test_loss),
        "test_ppl": float(test_ppl),
        "train_time_sec": round(train_time, 2),
    }
    print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
    return model, hist, row

def main():
    print("device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    results = []
    models = {}
    for cell in ["lstm", "gru"]:
        model, hist, row = train_model(cell)
        models[cell] = model
        results.append(row)

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # generation samples for the best model
    best = min(results, key=lambda r: r["test_loss"])
    best_cell = best["model"].lower()
    model = models[best_cell]
    prompts = ["", "Приходит мужик", "Вовочка", "Жена говорит мужу", "- Доктор,"]
    samples = []
    for prompt in prompts:
        for temp in [0.7, 0.9, 1.1]:
            text = generate(model, prompt=prompt, max_new=60, temperature=temp, top_k=50, top_p=0.9, repetition_penalty=1.1)
            samples.append({"prompt": prompt, "temperature": temp, "text": text})
            print(f"[{best_cell} T={temp}] {prompt!r} -> {text}", flush=True)
    with open(os.path.join(OUT, "generated_samples.json"), "w", encoding="utf-8") as f:
        json.dump({"best_model": best_cell, "samples": samples}, f, ensure_ascii=False, indent=2)

    # comparison chart
    fig, ax = plt.subplots(figsize=(6, 4))
    names = [r["model"] for r in results]
    vals = [r["test_ppl"] for r in results]
    bars = ax.bar(names, vals, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Перплексия на тесте")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "comparison_ppl.png"), dpi=200)
    plt.close(fig)
    print("DONE", json.dumps(results, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
