import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_blocks import Block


print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

import sentencepiece as spm

with open("corpus_jaringan.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Mode 1: BPE Tokenization
print("=== Mode 1: BPE Tokenization ===")
spm.SentencePieceTrainer.Train(
    input="corpus_jaringan.txt",
    model_prefix="tokenizer",
    vocab_size=200,
    model_type="bpe"
)
sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")
ids = sp.encode(text, out_type=int)
data = torch.tensor(ids, dtype=torch.long)
print("Vocab size (BPE):", sp.get_piece_size())
print("Token count:", len(ids))

vocab_size = sp.get_piece_size()

block_size = 6
embedding_dim = 32
n_heads = 2
n_layers = 2
lr = 1e-3
epochs = 1500


def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y


class JaringanGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


# Training BPE
model = JaringanGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
for step in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step}, loss={loss.item():.4f}")

context = torch.tensor([sp.encode("Jaringan komputer adalah")], dtype=torch.long)
out = model.generate(context, max_new_tokens=100)
print("Generated text (BPE):")
print(sp.decode(out[0].tolist()))


# Mode 2: Unigram Tokenization
print("=== Mode 2: Unigram Tokenization ===")
spm.SentencePieceTrainer.Train(
    input="corpus_jaringan.txt",
    model_prefix="tokenizer_unigram",
    vocab_size=200,
    model_type="unigram"
)
sp2 = spm.SentencePieceProcessor()
sp2.load("tokenizer_unigram.model")
ids2 = sp2.encode(text, out_type=int)
data2 = torch.tensor(ids2, dtype=torch.long)
print("Vocab size (Unigram):", sp2.get_piece_size())
print("Token count:", len(ids2))

vocab_size2 = sp2.get_piece_size()

model2 = JaringanGPT.__new__(JaringanGPT)
nn.Module.__init__(model2)
model2.token_embedding = nn.Embedding(vocab_size2, embedding_dim)
model2.position_embedding = nn.Embedding(block_size, embedding_dim)
model2.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
model2.ln_f = nn.LayerNorm(embedding_dim)
model2.head = nn.Linear(embedding_dim, vocab_size2)

optimizer2 = torch.optim.AdamW(model2.parameters(), lr=lr)

def get_batch2(batch_size=16):
    ix = torch.randint(len(data2) - block_size, (batch_size,))
    x = torch.stack([data2[i:i+block_size] for i in ix])
    y = torch.stack([data2[i+1:i+block_size+1] for i in ix])
    return x, y

for step in range(epochs):
    xb, yb = get_batch2()
    logits, loss = model2(xb, yb)
    optimizer2.zero_grad()
    loss.backward()
    optimizer2.step()
    if step % 300 == 0:
        print(f"Step {step}, loss={loss.item():.4f}")

context2 = torch.tensor([sp2.encode("Jaringan komputer adalah")], dtype=torch.long)
out2 = model2.generate(context2, max_new_tokens=100)
print("Generated text (Unigram):")
print(sp2.decode(out2[0].tolist()))


# Mode 3: Char Tokenization
print("=== Mode 3: Char Tokenization ===")
chars = sorted(list(set(text)))
vocab_size3 = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode3 = lambda s: [stoi[c] for c in s if c in stoi]
decode3 = lambda l: "".join([itos[i] for i in l])
ids3 = encode3(text)
data3 = torch.tensor(ids3, dtype=torch.long)
print("Vocab size (Char):", vocab_size3)
print("Token count:", len(ids3))

model3 = JaringanGPT.__new__(JaringanGPT)
nn.Module.__init__(model3)
model3.token_embedding = nn.Embedding(vocab_size3, embedding_dim)
model3.position_embedding = nn.Embedding(block_size, embedding_dim)
model3.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
model3.ln_f = nn.LayerNorm(embedding_dim)
model3.head = nn.Linear(embedding_dim, vocab_size3)

optimizer3 = torch.optim.AdamW(model3.parameters(), lr=lr)

def get_batch3(batch_size=16):
    ix = torch.randint(len(data3) - block_size, (batch_size,))
    x = torch.stack([data3[i:i+block_size] for i in ix])
    y = torch.stack([data3[i+1:i+block_size+1] for i in ix])
    return x, y

for step in range(epochs):
    xb, yb = get_batch3()
    logits, loss = model3(xb, yb)
    optimizer3.zero_grad()
    loss.backward()
    optimizer3.step()
    if step % 300 == 0:
        print(f"Step {step}, loss={loss.item():.4f}")

context3 = torch.tensor([encode3("Jaringan komputer adalah")], dtype=torch.long)
out3 = model3.generate(context3, max_new_tokens=100)
print("Generated text (Char):")
print(decode3(out3[0].tolist()))

print("=== Selesai ===")