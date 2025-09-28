#!/usr/bin/python
# -*- coding:utf-8 -*-

import math
import torch
from torch import nn
import torch.optim as optim

# 1. 数据准备 + tokenizer & vocab
# 我们先用一个非常小的数据集做中译英实验
train_pairs = [
    ("我 爱 你", "i love you"),
    ("你 好", "hello"),
    ("我 是 学生", "i am a student"),
    ("你 是 老师", "you are a teacher"),
]

# 特殊符号
# 填充符，在批处理时对齐序列长度
PAD_TOKEN = "<pad>"
# 句子开始符，提示解码器从这里开始生成
START_TOKEN = "<start>"
# 句子结束符，告诉解码器生成可以停止了
END_TOKEN = "<end>"

# 简单的tokenizer，按照空格切分
class Tokenizer:
    def __init__(self, input):
        vocab = {PAD_TOKEN: 0, START_TOKEN: 1, END_TOKEN: 2}
        lastIdx = len(vocab)
        for sent in input:
            for token in sent.split():
                if token not in vocab:
                    vocab[token] = lastIdx
                    lastIdx += 1
        # 在 编码（encode） 时用 self.vocab 把词转成 ID；
        # 因为神经网络只能处理数字，不认识文字
        self.vocab = vocab
        # 在解码时（decode），用self.inverseVocab将ID 转成词
        self.inverseVocab = {i: t for t, i in vocab.items()}

    def encoder(self, text):
        return [self.vocab[word] for word in text.split()]

    def decoder(self, ids):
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

src_input = [src for src, _ in train_pairs]
tgt_texts = [tgt for _, tgt in train_pairs]

srcTokenizer = Tokenizer(src_input)
tgtTokenizer = Tokenizer(tgt_texts)

# 测试一下
print("SRC vocab:", srcTokenizer.vocab)
print("TGT vocab:", tgtTokenizer.vocab)

# src_ids = srcTokenizer.encoder("我 爱 你")
# tgt_words = tgtTokenizer.decoder([1, 3, 4, 5, 2])
# print("src_ids:", src_ids)
# print("tgt_words:", tgt_words)

MAX_LEN = 10  # 简化处理，统一长度
# 2. 构造训练输入
# src： 源句子 + END_TOKEN → 输入到 Encoder
# target_input: START_TOKEN + 目标句子 → Decoder 输入
# target_real: 目标句子 + END_TOKEN → 计算损失
def example(src_sentence, tgt_sentence):
    src_ids = srcTokenizer.encoder(src_sentence)
    target_ids = tgtTokenizer.encoder(tgt_sentence)

    # 源句子：直接加END_TOKEN
    src = src_ids + [srcTokenizer.vocab[END_TOKEN]]
    # 目标输入：加START_TOKEN
    target_inputs = [tgtTokenizer.vocab[START_TOKEN]] + target_ids
    # 真是输出: target + END_TOKEN
    target_real = target_ids + [tgtTokenizer.vocab[END_TOKEN]]

    # pad 到 MAX_LEN
    src = src + [srcTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(src))
    target_inputs = target_inputs + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(target_inputs))
    target_real = target_real + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(target_real))

    return src[:MAX_LEN], target_inputs[:MAX_LEN], target_real[:MAX_LEN]

src, tgt_input, tgt_real = example("我 爱 你", "i love you")
print("src:", src)
print("tgt_input:", tgt_input)
print("tgt_real:", tgt_real)

# Transformer 没有循环或卷积，所以模型本身无法知道序列中 token 的顺序。
# 解决方案：在 token embedding 上加一个与位置相关的向量，告诉模型“这是第几个 token”
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        # 一个列向量 [0,1,2,...,max_len-1]^T
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 每个 embedding 维度的缩放系数，控制频率
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # shape (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

embeddingDim = 16
embedding = nn.Embedding(len(srcTokenizer.vocab), embeddingDim)
# batch = 1
sample_input = torch.tensor([src])
embedded = embedding(sample_input)
# print('embedded: ', embedded)
print('Embedding shape: ', embedded.shape)

pos_encoder = PositionalEncoding(embeddingDim, max_len=MAX_LEN)
encoded = pos_encoder(embedded)
# print("encoded: ", encoded)
print('After positional encoding shape: ', encoded.shape)

# ------------------- Scaled Dot-Product Attention -------------------
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # mask == 0 找到 mask 中值为 0 的位置（这些位置通常对应序列中的填充（pad）或未来位置，是需屏蔽的无效信息）
        # 将上述无效位置的注意力分数（scores）替换为float('-inf')—— 后续经过 softmax 时，负无穷会被映射为 0，确保模型不会关注这些无效位置
        scores = scores.masked_fill(mask == 0, float('-inf'))
    # dim=-1 表示在张量的 “最后一个维度”（通常对应 “序列长度” 维度，即每个位置对其他所有位置的分数）上做归一化；
    attn = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn, V)

    return output, attn

# ------------------- Multi-Head Attention -------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        # self.W_q(x) 先通过线性层将输入x映射为 Q 向量（维度仍为[batch_size, seq_len, d_model]）
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, x, kv=None, mask=None):
        # kv 用于 Encoder-Decoder Attention
        # 当 kv=None → Self-Attention 模式
        #
        # Q = K = V = x
        #
        # 当 kv 不为空 → Encoder-Decoder Attention 模式
        #
        # Q = x（Decoder 的 token 向量）
        #
        # K = V = kv（Encoder 输出）
        if kv is None:
            kv = x
        batch_size, seq_len, d_model = x.size()
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)
        K = self.W_k(kv).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)
        V = self.W_v(kv).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)

        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1,2).contiguous().view(batch_size, seq_len, d_model)
        out = self.fc(out)
        return out

# ------------------- Feed-Forward Network -------------------
class FeedForward(nn.Module):
    # 负责 “特征升维”—— 将输入的d_model维特征（每个位置的特征向量）映射到更高的d_ff维空间
    # d_ff通常是d_model的 4 倍
    def __init__(self, d_model, d_ff=64):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))

# ------------------- Encoder Layer -------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # 这个顺序让 “注意力交互”“非线性增强”“信息保留”“分布稳定” 四个目标形成闭环，
        # 是 Transformer 能高效学习序列特征的关键设计之一
        x2 = self.mha(x, mask)
        x = self.norm1(x + x2)
        x2 = self.ffn(x)
        x = self.norm2(x + x2)
        return x

# ------------------- Full Encoder -------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=500):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        x = self.embedding(x)           # token -> embedding
        x = self.pos_encoder(x)         # 加上位置编码
        for layer in self.layers:
            x = layer(x, mask)          # 经过每一层 Encoder Layer
        return x


num_heads = 4
d_ff = 64
num_layers = 2
vocab_size = len(srcTokenizer.vocab)

encoder = Encoder(vocab_size, embeddingDim, num_heads, d_ff, num_layers, max_len=MAX_LEN)
src_tensor = torch.tensor([src])  # batch=1
encoder_output = encoder(src_tensor)
print('encoder_output: ', encoder_output)
print("Encoder output shape [batch, seq_len, d_model]:", encoder_output.shape)
# [batch, seq_len, d_model]

# ------------------- Decoder Layer -------------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.enc_dec_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_output, tgt_mask=None, enc_mask=None):
        # 1. Masked Self-Attention
        x2 = self.self_attn(x, mask=tgt_mask)
        x = self.norm1(x + x2)
        # 2. Encoder-Decoder Attention
        x2 = self.enc_dec_attn(x, kv=enc_output, mask=enc_mask)
        x = self.norm2(x + x2)
        # 3. Feed-Forward
        x2 = self.ffn(x)
        x = self.norm3(x + x2)
        return x

# ------------------- Full Decoder -------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=500):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x, enc_output, tgt_mask=None, enc_mask=None):
        x = self.embedding(x)
        x = self.pos_encoder(x)
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, enc_mask)
        logits = self.fc_out(x)  # 输出每个 token 的词概率
        return logits

# 初始化 Decoder
decoder = Decoder(vocab_size=len(tgtTokenizer.vocab),
                  d_model=embeddingDim,
                  num_heads=num_heads,
                  d_ff=d_ff,
                  num_layers=num_layers,
                  max_len=MAX_LEN)
tgt_tensor = torch.tensor([tgt_input])   # batch=1
logits = decoder(tgt_tensor, encoder_output)
print("Decoder output shape [batch, seq_len, vocab_size]:", logits.shape)
# shape: [batch, seq_len, vocab_size]

epochs = 50
learning_rate = 0.01
criterion = nn.CrossEntropyLoss(ignore_index=tgtTokenizer.vocab[PAD_TOKEN])
optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=learning_rate)

# 训练数据
train_data = [example(src, tgt) for src, tgt in train_pairs]

for epoch in range(epochs):
    total_loss = 0
    for src_ids, tgt_input_ids, tgt_real_ids in train_data:
        src_tensor = torch.tensor([src_ids])
        tgt_input_tensor = torch.tensor([tgt_input_ids])
        tgt_real_tensor = torch.tensor([tgt_real_ids])

        optimizer.zero_grad()
        enc_out = encoder(src_tensor)
        logits = decoder(tgt_input_tensor, enc_out)

        loss = criterion(logits.view(-1, len(tgtTokenizer.vocab)),
                         tgt_real_tensor.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

def generate(src_sentence, max_len=MAX_LEN):
    # 1. 编码源句子，填充到 MAX_LEN
    src_ids = srcTokenizer.encoder(src_sentence) + [srcTokenizer.vocab[END_TOKEN]]
    src_ids += [srcTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(src_ids))
    src_tensor = torch.tensor([src_ids])

    # 2. 经过 Encoder 得到上下文表示
    enc_output = encoder(src_tensor)

    # 3. Decoder 初始输入：<START>
    tgt_ids = [tgtTokenizer.vocab[START_TOKEN]]

    for _ in range(max_len):
        # 填充到 MAX_LEN
        tgt_tensor = torch.tensor([tgt_ids + [tgtTokenizer.vocab[PAD_TOKEN]] * (MAX_LEN - len(tgt_ids))])
        # Decoder 前向
        logits = decoder(tgt_tensor, enc_output)
        # 取最后一个位置的 token
        next_id = torch.argmax(logits[0, len(tgt_ids)-1]).item()

        # 遇到 <END> 就停止
        if next_id == tgtTokenizer.vocab[END_TOKEN]:
            break
        tgt_ids.append(next_id)

    # 解码成可读句子，去掉 <START>
    return tgtTokenizer.decoder(tgt_ids[1:])

result = generate("我 爱 你")
print("生成结果1:", result)

result2 = generate("你 是 老师")
print("生成结果2:", result2)

