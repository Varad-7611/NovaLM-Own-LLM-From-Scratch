
# 🚀 Build Own LLM From Scratch: A Step-by-Step Engineering Guide

This guide explains how to design, train, and build **NovaLM**, a 5.2M parameter decoder-only language model, from scratch using PyTorch and the Hugging Face ecosystem.

---

## 📂 Step 1: Preparing the Dataset
To train a language model, you need a high-quality text corpus. NovaLM is trained on **TinyStories**, a dataset filled with short stories designed for young children, which contains a simplified vocabulary suitable for a small-scale LLM.

1. **Streaming Data:** We load the dataset in streaming mode to manage memory efficiently.
2. **Text Cleaning:** Standardize whitespace and remove empty strings.
3. **Splitting:** Split the cleaned dataset into 90% Training, 5% Validation, and 5% Test splits.

---

## ✂️ Step 2: Training a Custom Tokenizer
Neural networks do not understand raw text; we must convert words/subwords into numbers (Token IDs) using a **Byte-Pair Encoding (BPE)** tokenizer.

- We initialize a BPE tokenizer using a byte-level pre-tokenizer to handle whitespace correctly.
- We train the tokenizer on our dataset with a target vocabulary size of **8,000 unique tokens**.
- Special control tokens are added to indicate context boundaries:
  - `[PAD]` (0): For sequence padding.
  - `[UNK]` (1): For unknown characters.
  - `[BOS]` (2): Beginning of stream.
  - `[EOS]` (3): End of stream.

---

## 🏗️ Step 3: Architecture Design (Decoder-Only Transformer)

### 1. 🔤 Token & Position Embeddings
Tokens are projected into a continuous 256-dimensional space (`n_embd = 256`). Since Transformers have no recurrence or convolution, we add **Learnable Positional Embeddings** of the same dimension to capture word order.

### 2. 🔍 Causal Multi-Head Attention
This is the core of the model where token dependencies are learned. 
- **Query, Key, Value Projections:** Tokens are projected into $Q$, $K$, and $V$.
- **Causal Masking:** A lower-triangular mask (using `-inf`) is applied to attention scores before softmax to ensure that token $T$ can only attend to previous tokens ($1$ to $T$), preserving the autoregressive property.
- **Multi-Head:** 4 heads (`n_head = 4`) run attention in parallel on lower-dimensional subspaces to capture different patterns.

### 3. ⚖️ Pre-Layer Normalization & Feed-Forward Block
We apply Layer Normalization *before* entering the Multi-Head Attention and Feed-Forward Networks (Pre-LN). The Feed-Forward Network consists of:
$$\text{Linear}(256 \to 1024) \to \text{GELU} \to \text{Linear}(1024 \to 256)$$

### 4. 🔗 Weight Tying
To save memory, we tie (share) the weights of our initial token embedding layer with the final `lm_head` linear layer.

---

## 🏋️ Step 4: Autoregressive Training

### 1. 🎯 The Masked Language Modeling Objective
We pass batches of sequence context $x$ (size `128`) to predict target sequence $y$, which is shifted one step to the right. The loss function is the standard **Cross-Entropy Loss** over the vocabulary.

### 2. ⚙️ Training Pipeline
- **Optimizer:** `AdamW` with a learning rate of `3e-4`.
- **Gradient Clipping:** Gradients are clipped at `1.0` to avoid unstable training spikes.
- **Evaluation:** Calculate and monitor training and validation loss every 300 steps to detect overfitting.

---

## 🔮 Step 5: Text Generation (Inference)
During generation, we feed the prompt to the model to predict the probability distribution of the next token. We configure generation with three mechanisms:
1. **🌡️ Temperature Scaling:** Divides logits by a temperature $T$ before softmax. Lower temperatures ($< 1.0$) make predictions focused and deterministic, while higher values ($> 1.0$) increase diversity.
2. **👑 Top-K Filtering:** Restricts sampling to the top $K$ most likely tokens to avoid sampling nonsensical tokens.
3. **🎲 Multinomial Sampling:** Samples randomly based on the filtered probability distribution.

---

## 💾 Step 6: Saving and Deployment
After 3,000 steps of pretraining, the model is serialized securely:
1. **📦 Weights:** Saved in Hugging Face's secure `.safetensors` format.
2. **⚙️ Config:** Exported as a standard `config.json` representing all hyperparameters.
3. **🪙 Tokenizer:** Serialized into `tokenizer.json` to allow easy reloading.
```
