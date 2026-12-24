import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import os
import re
import json
import random
import time

import matplotlib.pyplot as plt

from datasets import load_dataset

torch.manual_seed(42)
random.seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

stories = [
    item["text"]
    for item in dataset.take(20000)
]

print("Total stories:", len(stories))

print("\nSample story:\n")
print(stories[0])

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


stories = [
    clean_text(text)
    for text in stories
    if text.strip()
]

stories = list(dict.fromkeys(stories))

random.shuffle(stories)

print("Total cleaned stories:", len(stories))

n = len(stories)

train_data = stories[:int(n * 0.90)]

val_data = stories[
    int(n * 0.90):int(n * 0.95)
]

test_data = stories[int(n * 0.95):]

print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_data))

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder

tokenizer = Tokenizer(
    BPE(unk_token="[UNK]")
)

tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = ByteDecoder()

tokenizer_trainer = BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    initial_alphabet=ByteLevel.alphabet(),
    special_tokens=[
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]"
    ]
)

tokenizer.train_from_iterator(
    train_data,
    trainer=tokenizer_trainer
)

tokenizer.save("tokenizer.json")

vocab_size = tokenizer.get_vocab_size()

print("Vocabulary size:", vocab_size)

text = "Once upon a time there was a little boy."

encoded = tokenizer.encode(text)

print("Original Text:", text)

print("\nTokens:", encoded.tokens)

print("\nToken IDs:", encoded.ids)

print("\nDecoded Text:")
print(tokenizer.decode(encoded.ids))

vocabulary = tokenizer.get_vocab()

sorted_vocab = sorted(
    vocabulary.items(),
    key=lambda item: item[1]
)

for token, token_id in sorted_vocab[:50]:
    print(token, ":", token_id)

eos_id = tokenizer.token_to_id("[EOS]")
bos_id = tokenizer.token_to_id("[BOS]")


def encode_dataset(texts):

    token_ids = []

    for text in texts:

        ids = tokenizer.encode(text).ids

        token_ids.extend(
            [bos_id] + ids + [eos_id]
        )

    return torch.tensor(
        token_ids,
        dtype=torch.long
    )


train_tokens = encode_dataset(train_data)
val_tokens = encode_dataset(val_data)
test_tokens = encode_dataset(test_data)

print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))
print("Testing tokens:", len(test_tokens))

batch_size = 32
block_size = 128

n_embd = 256
n_head = 4
n_layer = 4

dropout = 0.1
learning_rate = 3e-4
max_iters = 3000
eval_interval = 300
eval_iters = 30

def get_batch(split):

    data = {
        "train": train_tokens,
        "val": val_tokens,
        "test": test_tokens
    }[split]

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


x, y = get_batch("train")

print("Input shape:", x.shape)
print("Target shape:", y.shape)

print("\nInput token IDs:")
print(x[0][:10])

print("\nTarget token IDs:")
print(y[0][:10])

for i in range(10):

    input_text = tokenizer.decode(
        x[0][:i + 1].tolist()
    )

    target = tokenizer.id_to_token(
        y[0][i].item()
    )

    print(
        f"Input: {input_text!r}"
        f" --> Target: {target!r}"
    )

class Head(nn.Module):

    def __init__(self, head_size):

        super().__init__()

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(k.size(-1))

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(
            scores, dim=-1
        )

        weights = self.dropout(weights)

        output = weights @ v

        return output

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):

        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            num_heads * head_size,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        output = self.projection(output)

        return self.dropout(output)

class FeedForward(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(n_embd, 4 * n_embd),

            nn.GELU(),

            nn.Linear(4 * n_embd, n_embd),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)

class Block(nn.Module):

    def __init__(self):

        super().__init__()

        head_size = n_embd // n_head

        self.attention = MultiHeadAttention(
            n_head,
            head_size
        )

        self.feed_forward = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(
            self.ln1(x)
        )

        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x

class NovaLM(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layer)]
        )

        self.final_norm = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size,
            bias=False
        )

        self.apply(self.init_weights)

        # Weight tying
        self.lm_head.weight = (
            self.token_embedding.weight
        )

    def init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        pos_emb = self.position_embedding(
            torch.arange(T, device=idx.device)
        )

        x = token_emb + pos_emb

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

model = NovaLM().to(device)

print(model)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("\nTotal parameters:", total_parameters)

print(
    "Million parameters:",
    total_parameters / 1e6
)

for name, parameter in model.named_parameters():

    print(
        name,
        "| Shape:", tuple(parameter.shape),
        "| Parameters:", parameter.numel()
    )

weight = model.blocks[0].attention.heads[0].query.weight

print("Query weight shape:", weight.shape)

print("\nFirst 5 × 5 weights:")

print(
    weight[:5, :5].detach().cpu()
)

print("\nFeed-forward bias:")

print(
    model.blocks[0]
    .feed_forward.network[0]
    .bias[:10].detach().cpu()
)

text = "Once upon a time"

ids = tokenizer.encode(text).ids

input_ids = torch.tensor(
    [ids],
    device=device
)

embeddings = model.token_embedding(input_ids)

print("Token IDs:", ids)

print("Embedding shape:", embeddings.shape)

print("\nFirst token embedding:")

print(
    embeddings[0, 0, :20]
    .detach().cpu()
)

model.eval()

with torch.no_grad():

    positions = torch.arange(
        input_ids.shape[1],
        device=device
    )

    z = (
        model.token_embedding(input_ids)
        + model.position_embedding(positions)
    )

    z = model.blocks[0].ln1(z)

    head = model.blocks[0].attention.heads[0]

    q = head.query(z)
    k = head.key(z)
    v = head.value(z)

    scores = (
        q @ k.transpose(-2, -1)
    ) / math.sqrt(k.size(-1))

    T = input_ids.shape[1]

    scores = scores.masked_fill(
        head.tril[:T, :T] == 0,
        float("-inf")
    )

    attention = F.softmax(scores, dim=-1)

print("Query shape:", q.shape)
print("Key shape:", k.shape)
print("Value shape:", v.shape)

print("\nQuery values:")
print(q[0, :, :5])

print("\nAttention probabilities:")
print(attention[0])

plt.figure(figsize=(7, 6))

plt.imshow(
    attention[0].cpu().numpy(),
    cmap="viridis"
)

plt.colorbar()

tokens = tokenizer.encode(text).tokens

plt.xticks(
    range(len(tokens)),
    tokens,
    rotation=45
)

plt.yticks(
    range(len(tokens)),
    tokens
)

plt.title("Actual Self-Attention Heatmap")

plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")

plt.show()

@torch.no_grad()
def predict_next_token(prompt, top_k=10):

    model.eval()

    ids = tokenizer.encode(prompt).ids

    ids = [bos_id] + ids

    x = torch.tensor(
        [ids],
        device=device
    )

    x = x[:, -block_size:]

    logits, _ = model(x)

    next_logits = logits[0, -1]

    probabilities = F.softmax(
        next_logits,
        dim=-1
    )

    values, indices = torch.topk(
        probabilities,
        top_k
    )

    results = []

    for prob, token_id in zip(values, indices):

        token = tokenizer.decode(
            [token_id.item()]
        )

        results.append(
            (token, prob.item())
        )

        print(
            f"{token!r}: "
            f"{prob.item() * 100:.4f}%"
        )

    return results

prompt = "Once upon a time"

before_predictions = predict_next_token(prompt)

@torch.no_grad()
def generate(
    prompt,
    max_new_tokens=80,
    temperature=0.8,
    top_k=40,
    show_steps=False,
    greedy=False
):

    model.eval()

    ids = [bos_id] + tokenizer.encode(prompt).ids

    idx = torch.tensor(
        [ids],
        device=device
    )

    for step in range(max_new_tokens):

        context = idx[:, -block_size:]

        logits, _ = model(context)

        logits = logits[:, -1, :]

        logits = logits / max(temperature, 1e-6)

        # Prevent unwanted special tokens
        for special in ["[PAD]", "[UNK]", "[BOS]"]:
            logits[:, tokenizer.token_to_id(special)] = -float("inf")

        if top_k is not None:

            values, _ = torch.topk(
                logits,
                min(top_k, vocab_size)
            )

            logits = logits.masked_fill(
                logits < values[:, [-1]],
                float("-inf")
            )

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        if greedy:
            next_token = probabilities.argmax(
                dim=-1,
                keepdim=True
            )
        else:
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

        token_id = next_token.item()

        if show_steps:

            print(
                "Step:", step + 1,
                "| Token:", repr(
                    tokenizer.decode([token_id])
                ),
                "| Probability:",
                round(
                    probabilities[0, token_id].item(),
                    4
                )
            )

        idx = torch.cat(
            [idx, next_token],
            dim=1
        )

        if token_id == eos_id:
            break

    return tokenizer.decode(
        idx[0].tolist()
    )

before_output = generate(
    "Once upon a time",
    max_new_tokens=80,
    greedy=True
)

print("BEFORE TRAINING:\n")
print(before_output)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

model.train()

x, y = get_batch("train")

parameter = (
    model.blocks[0]
    .attention.heads[0]
    .query.weight
)

weight_before = parameter.detach().clone()

# Forward propagation
logits, loss = model(x, y)

print("Logits shape:", logits.shape)

print("Initial loss:", loss.item())

# Clear old gradients
optimizer.zero_grad()

# Backpropagation
loss.backward()

print("\nActual gradients:")

print(parameter.grad[:5, :5])

# Update model weights
optimizer.step()

weight_after = parameter.detach().clone()

print("\nWeights before update:")
print(weight_before[:5, :5])

print("\nWeights after update:")
print(weight_after[:5, :5])

print("\nDifference:")
print(
    (weight_after - weight_before)[:5, :5]
)

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = []

        for _ in range(eval_iters):

            x, y = get_batch(split)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results

train_losses = []
val_losses = []
training_steps = []

start_time = time.time()

for step in range(max_iters):

    model.train()

    x, y = get_batch("train")

    # Forward propagation
    logits, loss = model(x, y)

    # Clear previous gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update weights
    optimizer.step()

    # Evaluate model
    if step % eval_interval == 0:

        losses = estimate_loss()

        training_steps.append(step + 1)

        train_losses.append(
            losses["train"]
        )

        val_losses.append(
            losses["val"]
        )

        print(
            f"Step {step + 1}/{max_iters} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    # Save checkpoint
    if (step + 1) % 500 == 0:

        torch.save({
            "step": step + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        }, "checkpoint.pt")


print(
    "Training time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

plt.figure(figsize=(10, 5))

plt.plot(
    training_steps,
    train_losses,
    label="Training Loss"
)

plt.plot(
    training_steps,
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Training Steps")
plt.ylabel("Cross-Entropy Loss")
plt.title("NovaLM Pretraining Performance")

plt.legend()
plt.grid(True)
plt.show()

model.eval()

test_losses = []

with torch.no_grad():

    for _ in range(50):

        x, y = get_batch("test")

        _, loss = model(x, y)

        test_losses.append(loss.item())

test_loss = sum(test_losses) / len(test_losses)

perplexity = math.exp(test_loss)

print("Test Loss:", test_loss)

print("Perplexity:", perplexity)

after_output = generate(
    "Once upon a time",
    max_new_tokens=80,
    greedy=True
)

print("=" * 60)

print("BEFORE TRAINING:\n")
print(before_output)

print("=" * 60)

print("AFTER TRAINING:\n")
print(after_output)

after_predictions = predict_next_token(
    "Once upon a time"
)

import pandas as pd

before_df = pd.DataFrame(
    before_predictions,
    columns=["Token", "Before Probability"]
)

after_df = pd.DataFrame(
    after_predictions,
    columns=["Token", "After Probability"]
)

comparison = before_df.merge(
    after_df,
    on="Token",
    how="outer"
)

display(comparison)

output = generate(
    "Once upon a time",
    max_new_tokens=40,
    show_steps=True
)

print("\nFinal Generated Text:\n")
print(output)

from safetensors.torch import save_file

model_dir = "NovaLM-V1"

os.makedirs(model_dir, exist_ok=True)

weights = {
    name: tensor.detach().cpu().clone().contiguous()
    for name, tensor in model.state_dict().items()
}

save_file(
    weights,
    f"{model_dir}/model.safetensors"
)

tokenizer.save(
    f"{model_dir}/tokenizer.json"
)

config = {
    "model_type": "novalm",
    "vocab_size": vocab_size,
    "block_size": block_size,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "dropout": dropout,
    "total_parameters": total_parameters
}

with open(
    f"{model_dir}/config.json",
    "w"
) as f:

    json.dump(config, f, indent=4)

print("Model saved successfully!")

size = os.path.getsize(
    f"{model_dir}/model.safetensors"
)

print(
    "Model size:",
    round(size / (1024 ** 2), 2),
    "MB"
)

from google.colab import drive

drive.mount("/content/drive")

import shutil

shutil.copytree(
    model_dir,
    "/content/drive/MyDrive/NovaLM-V1",
    dirs_exist_ok=True
)

shutil.copy(
    "checkpoint.pt",
    "/content/drive/MyDrive/NovaLM-V1/checkpoint.pt"
)

prompt = "Hi"

response = generate(
    prompt,
    max_new_tokens=50,
    temperature=0.7,
    top_k=40
)

print("User:", prompt)
print("Local-LMM:", response)