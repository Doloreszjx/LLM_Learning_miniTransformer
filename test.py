#!/usr/bin/python
# -*- coding:utf-8 -*-

"""
Minimal Transformer (PyTorch) - Completed Step
- 在你提供的核心代码基础上我做了若干修正与补全：
  1. 修复了 MultiHeadAttention / EncoderLayer / DecoderLayer 中参数传递的小 bug（确保 mask 使用关键字传入）。
  2. 统一并实现了 mask 生成函数：padding mask、look-ahead mask、以及组合的 tgt mask（broadcastable）。
  3. 调整了 scaled dot-product attention 的 mask 语义（mask 为 bool，True 表示允许，False 表示屏蔽）。
  4. 在 embedding 上加上 sqrt(d_model) 缩放（论文做法）。
  5. 将 MultiHeadAttention 返回 attn（便于可视化或调试），并在 Encoder/Decoder 层中正确处理。
  6. 补全训练循环：使用 create_masks、CrossEntropyLoss(ignore_index=pad_idx)、Adam 优化器。
  7. 实现简单的贪心生成函数 generate()（使用逐步解码并生成 mask）。

用法：直接运行本脚本（需要安装 torch）即可看到训练 loss 以及示例生成结果。

本实现仍然是教学用途的最小版本，省略了分布式/性能优化、checkpoint、学习率调度等工程细节。
"""

import math
import torch
from torch import nn
import torch.optim as optim

# ---------------------- 数据 & Tokenizer ----------------------
train_pairs = [
    ("我 爱 你", "i love you"),
    ("你 好", "hello"),
    ("我 是 学生", "i am a student"),
    ("你 是 老师", "you are a teacher"),
]

PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"

class Tokenizer:
    def __init__(self, input_sents):
        vocab = {PAD_TOKEN: 0, START_TOKEN: 1, END_TOKEN: 2}
        lastIdx = len(vocab)
        for sent in input_sents:
            for token in sent.split():
                if token not in vocab:
                    vocab[token] = lastIdx
                    lastIdx += 1
        self.vocab = vocab
        self.inverseVocab = {i: t for t, i in vocab.items()}

    def encode(self, text):
        return [self.vocab[word] for word in text.split()]

    def decode(self, ids):
        tokens = []
        for i in ids:
            if i == self.vocab[END_TOKEN]:
                break
            if i not in self.inverseVocab:
                continue
            token = self.inverseVocab[i]
            if token not in [PAD_TOKEN, START_TOKEN, END_TOKEN]:
                tokens.append(token)
        return ' '.join(tokens)

src_texts = [src for src, _ in train_pairs]
tgt_texts = [tgt for _, tgt in train_pairs]

srcTokenizer = Tokenizer(src_texts)
tgtTokenizer = Tokenizer(tgt_texts)

print("SRC vocab:", srcTokenizer.vocab)
print("TGT vocab:", tgtTokenizer.vocab)

# ---------------------- 数据构造 ----------------------
MAX_LEN = 10

def example(src_sentence, tgt_sentence):
    src_ids = srcTokenizer.encode(src_sentence)
    tgt_ids = tgtTokenizer.encode(tgt_sentence)

    # src: 末尾加 END
    src = src_ids + [srcTokenizer.vocab[END_TOKEN]]
    # tgt_input: START + tgt
    tgt_input = [tgtTokenizer.vocab[START_TOKEN]] + tgt_ids
    # tgt_real: tgt + END
    tgt_real = tgt_ids + [tgtTokenizer.vocab[END_TOKEN]]

    # pad
    src = src + [srcTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(src))
    tgt_input = tgt_input + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(tgt_input))
    tgt_real = tgt_real + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(tgt_real))

    return src[:MAX_LEN], tgt_input[:MAX_LEN], tgt_real[:MAX_LEN]

# ---------------------- Positional Encoding ----------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

# ---------------------- Masks ----------------------

def create_padding_mask(seq, pad_idx):
    # seq: (batch, seq_len)
    # return: (batch, 1, 1, seq_len)  dtype=bool, True means allowed (not pad)
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask


def create_look_ahead_mask(size):
    # returns (1,1,size,size) boolean lower-triangular mask (True allowed)
    mask = torch.tril(torch.ones((size, size), dtype=torch.bool))
    return mask.unsqueeze(0).unsqueeze(0)


def create_masks(src, tgt, pad_idx):
    # src: (batch, src_len), tgt: (batch, tgt_len)
    src_mask = create_padding_mask(src, pad_idx)            # (batch,1,1,src_len)
    tgt_padding_mask = create_padding_mask(tgt, pad_idx)    # (batch,1,1,tgt_len)
    look_ahead = create_look_ahead_mask(tgt.size(1)).to(tgt.device)  # (1,1,tgt_len,tgt_len)
    # combine look-ahead (1,1,tgt_len,tgt_len) with tgt_padding_mask (batch,1,1,tgt_len)
    # broadcasting yields (batch,1,tgt_len,tgt_len)
    tgt_mask = look_ahead & tgt_padding_mask
    # memory mask: use src padding mask (batch,1,1,src_len)
    memory_mask = src_mask
    return src_mask, tgt_mask, memory_mask

# ------------------- Scaled Dot-Product Attention -------------------

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q,K,V: (batch, heads, q_len, d_k) / (batch, heads, k_len, d_k)
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # (batch, heads, q_len, k_len)
    if mask is not None:
        # mask: boolean, True indicates allowed, False indicates masked
        # mask must be broadcastable to scores shape
        scores = scores.masked_fill(~mask, float('-1e9'))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, V)
    return out, attn

# ------------------- Multi-Head Attention -------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        # 将多头整合后的特征映射回d_model维度，适配后续模块
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, kv=None, mask=None):
        # x: (batch, q_len, d_model)
        # kv: (batch, kv_len, d_model) or None
        if kv is None:
            # kv = x —— Q、K、V 均来自同一输入（同一序列）
            kv = x
        batch_size = x.size(0)
        q_len = x.size(1)
        kv_len = kv.size(1)

        Q = self.W_q(x).view(batch_size, q_len, self.num_heads, self.d_k).transpose(1, 2)  # (batch, heads, q_len, d_k)
        K = self.W_k(kv).view(batch_size, kv_len, self.num_heads, self.d_k).transpose(1, 2)  # (batch, heads, kv_len, d_k)
        V = self.W_v(kv).view(batch_size, kv_len, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            # mask should be boolean and broadcastable to (batch, heads, q_len, kv_len)
            mask = mask.to(Q.device)
            # expand along heads if needed (broadcast will handle it)

        out, attn = scaled_dot_product_attention(Q, K, V, mask=mask)
        out = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        out = self.W_o(out)
        out = self.dropout(out)
        return out, attn

# ------------------- Feed-Forward -------------------
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=64, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(x))))

# ------------------- Encoder Layer -------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # self-attention
        x2, _ = self.mha(x, mask=mask)
        # 处理自注意力模块的输出，为前馈网络提供稳定输入
        x = self.norm1(x + self.dropout(x2))
        # feed-forward
        x2 = self.ffn(x)
        # 处理前馈网络的输出，为下一层提供稳定输入
        x = self.norm2(x + self.dropout(x2))
        return x

# ------------------- Encoder -------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=500, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        # 编码器层列表，用nn.ModuleList包装num_layers个EncoderLayer（如 6 层），
        # 通过多层堆叠逐步强化序列特征
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # scale embeddings 平衡嵌入向量的数值范围（避免后续注意力计算时数值过小， 数值过小容易被忽略）；
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        # 多层编码器层处理：循环遍历self.layers，让特征经过每一层EncoderLayer的 “自注意力 + 前馈网络” 优化，
        # 最终输出包含全局依赖的序列特征，供解码器使用。
        for layer in self.layers:
            x = layer(x, mask)
        return x

# ------------------- Decoder Layer -------------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # 编码器 - 解码器注意力层，关联目标序列（Q）与编码器输出的源序列（K/V），
        # 实现 “目标词” 对 “源词” 的语义对齐（如翻译中 “apple” 对应 “苹果”）；
        self.enc_dec_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, enc_mask=None):
        # masked self-attention
        x2, _ = self.self_attn(x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(x2))
        # encoder-decoder attention
        x2, _ = self.enc_dec_attn(x, kv=enc_output, mask=enc_mask)
        x = self.norm2(x + self.dropout(x2))
        # feed forward
        x2 = self.ffn(x)
        x = self.norm3(x + self.dropout(x2))
        return x

# ------------------- Decoder -------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=500, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        # 将解码器输出的语义特征映射为词表级别的概率预测基础
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, enc_mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, enc_mask)
        logits = self.fc_out(x)
        return logits

# ------------------- Training / Wrapper -------------------
class SimpleTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128, num_heads=4, d_ff=512, num_layers=2, max_len=500):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
        # 可选的权重共享（decoder 输出层与 decoder embedding）
        # self.decoder.fc_out.weight = self.decoder.embedding.weight

    def forward(self, src, tgt_input, src_pad_idx, tgt_pad_idx):
        # src: (batch, src_len), tgt_input: (batch, tgt_len)
        src_mask, tgt_mask, memory_mask = create_masks(src, tgt_input, tgt_pad_idx)
        enc_out = self.encoder(src, mask=src_mask)
        logits = self.decoder(tgt_input, enc_out, tgt_mask=tgt_mask, enc_mask=memory_mask)
        return logits

# ------------------- Setup & Train -------------------

d_model = 128
num_heads = 4
num_layers = 2
d_ff = 256
batch_size = 2

model = SimpleTransformer(src_vocab_size=len(srcTokenizer.vocab),
                          tgt_vocab_size=len(tgtTokenizer.vocab),
                          d_model=d_model,
                          num_heads=num_heads,
                          d_ff=d_ff,
                          num_layers=num_layers,
                          max_len=MAX_LEN)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=tgtTokenizer.vocab[PAD_TOKEN])

# prepare train data
train_data = [example(s, t) for s, t in train_pairs]

# a tiny training loop
model.train()
for epoch in range(200):
    total_loss = 0.0
    for src_ids, tgt_input_ids, tgt_real_ids in train_data:
        src_tensor = torch.tensor([src_ids])
        tgt_input_tensor = torch.tensor([tgt_input_ids])
        tgt_real_tensor = torch.tensor([tgt_real_ids])

        optimizer.zero_grad()
        logits = model(src_tensor, tgt_input_tensor, srcTokenizer.vocab[PAD_TOKEN], tgtTokenizer.vocab[PAD_TOKEN])
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_real_tensor.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ------------------- Greedy generate -------------------

def generate(model, src_sentence, max_len=MAX_LEN):
    model.eval()
    with torch.no_grad():
        src_ids = srcTokenizer.encode(src_sentence) + [srcTokenizer.vocab[END_TOKEN]]
        src_ids += [srcTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(src_ids))
        src_tensor = torch.tensor([src_ids])

        enc_out = model.encoder(src_tensor, mask=create_padding_mask(src_tensor, srcTokenizer.vocab[PAD_TOKEN]))

        tgt_ids = [tgtTokenizer.vocab[START_TOKEN]]
        for _ in range(max_len - 1):
            tgt_tensor = torch.tensor([tgt_ids + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(tgt_ids))])
            src_mask, tgt_mask, memory_mask = create_masks(src_tensor, tgt_tensor, tgtTokenizer.vocab[PAD_TOKEN])
            logits = model.decoder(tgt_tensor, enc_out, tgt_mask=tgt_mask, enc_mask=memory_mask)
            next_id = torch.argmax(logits[0, len(tgt_ids)-1]).item()
            if next_id == tgtTokenizer.vocab[END_TOKEN]:
                break
            tgt_ids.append(next_id)

        # decode without the START token
        return tgtTokenizer.decode(tgt_ids[1:])

# test generate
print("Generate example: 我 爱 你 ->", generate(model, "我 爱 你"))
print("Generate example: 你 好 ->", generate(model, "你 好"))

# 结束
