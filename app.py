import os
import re
import math
import pickle
import torch
import torch.nn as nn

# =====================================================================
# 1. ARCHITECTURE BLUEPRINT (Must match Colab exactly)
# =====================================================================
class CustomEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.weights = nn.Parameter(torch.randn(vocab_size, d_model) / math.sqrt(d_model))
    def forward(self, token_ids):
        return self.weights[token_ids] * math.sqrt(self.d_model)

class FFNModule(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=100):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        Q = self.w_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None: scores = scores.masked_fill(mask == 0, -1e9)
        return self.w_out(torch.matmul(torch.softmax(scores, dim=-1), V).transpose(1, 2).contiguous().view(batch_size, -1, self.d_model))

class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFNModule(d_model, d_ff)
    def forward(self, x, src_mask=None):
        x = self.norm1(x + self.attention(q=x, k=x, v=x, mask=src_mask))
        return self.norm2(x + self.ffn(x))

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.ffn = FFNModule(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.norm1(x + self.self_attention(q=x, k=x, v=x, mask=tgt_mask))
        x = self.norm2(x + self.cross_attention(q=x, k=enc_output, v=enc_output, mask=src_mask))
        return self.norm3(x + self.ffn(x))

class SanskritToEnglishTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len=32):
        super().__init__()
        self.src_embedding = CustomEmbedding(src_vocab_size, d_model)
        self.tgt_embedding = CustomEmbedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        self.encoder_layers = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.decoder_layers = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
    def make_src_mask(self, src): return (src != 0).unsqueeze(1).unsqueeze(2)
    def make_tgt_mask(self, tgt):
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones((tgt.size(1), tgt.size(1)), device=tgt.device)).bool()
        return tgt_pad_mask & causal_mask

# Helper definitions for tokenization used by class hooks
class CustomBPETokenizer:
    def __init__(self, vocab_size=3000):
        self.vocab_size = vocab_size
        self.special_tokens = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
        self.vocab = {}
        self.inverse_vocab = {}

    def _get_stats(self, ids):
        from collections import Counter
        counts = Counter()
        for id_list in ids:
            for pair in zip(id_list, id_list[1:]): counts[pair] += 1
        return counts

    def _merge(self, ids, pair, idx):
        new_ids = []
        for id_list in ids:
            new_list = []
            i = 0
            while i < len(id_list):
                if i < len(id_list) - 1 and (id_list[i], id_list[i+1]) == pair:
                    new_list.append(idx)
                    i += 2
                else:
                    new_list.append(id_list[i])
                    i += 1
            new_ids.append(new_list)
        return new_ids

    def train(self, texts):
        unique_chars = sorted(list(set("".join(texts))))
        self.vocab = {tok: idx for idx, tok in enumerate(unique_chars, start=len(self.special_tokens))}
        self.vocab.update(self.special_tokens)
        self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}
        
        ids = [[self.vocab[char] for char in text] for text in texts]
        num_merges = self.vocab_size - len(self.vocab)
        current_new_id = len(self.vocab)
        
        for _ in range(num_merges):
            stats = self._get_stats(ids)
            if not stats: break
            best_pair = max(stats, key=stats.get)
            new_token_str = self.inverse_vocab[best_pair[0]] + self.inverse_vocab[best_pair[1]]
            self.vocab[new_token_str] = current_new_id
            self.inverse_vocab[current_new_id] = new_token_str
            ids = self._merge(ids, best_pair, current_new_id)
            current_new_id += 1

    def encode(self, text, add_special_tokens=False):
        from collections import Counter
        token_ids = [self.vocab.get(char, self.vocab["[UNK]"]) for char in text]
        while len(token_ids) >= 2:
            stats = Counter(zip(token_ids, token_ids[1:]))
            mergeable_pairs = {
                pair: self.vocab[self.inverse_vocab[pair[0]] + self.inverse_vocab[pair[1]]] 
                for pair in stats if (self.inverse_vocab.get(pair[0], '') + self.inverse_vocab.get(pair[1], '')) in self.vocab
            }
            if not mergeable_pairs: break
            best_pair = min(mergeable_pairs, key=lambda p: mergeable_pairs[p])
            new_id = mergeable_pairs[best_pair]
            
            new_token_ids = []
            i = 0
            while i < len(token_ids):
                if i < len(token_ids) - 1 and (token_ids[i], token_ids[i+1]) == best_pair:
                    new_token_ids.append(new_id)
                    i += 2
                else:
                    new_token_ids.append(token_ids[i])
                    i += 1
            token_ids = new_token_ids

        if add_special_tokens:
            token_ids = [self.vocab["[BOS]"]] + token_ids + [self.vocab["[EOS]"]]
        return token_ids

    def decode(self, ids):
        tokens = [self.inverse_vocab.get(idx, "[UNK]") for idx in ids]
        return "".join([t for t in tokens if t not in self.special_tokens]) 

# =====================================================================
# 2. LOCAL INFERENCE & APPLICATION LOOP
# =====================================================================
def local_translate(model, sentence, skt_tokenizer, eng_tokenizer, device, max_len=32):
    model.eval()
    clean_skt = re.sub(re.compile(r'[।॥\d\.\s\[\]\(\)]+$'), '', sentence).strip()
    skt_tokens = skt_tokenizer.encode(clean_skt, add_special_tokens=False)[:max_len]
    skt_padded = skt_tokens + [0] * (max_len - len(skt_tokens))
    
    src_tensor = torch.tensor([skt_padded], dtype=torch.long).to(device)
    src_mask = model.make_src_mask(src_tensor)
    
    with torch.no_grad():
        enc_x = model.positional_encoding(model.src_embedding(src_tensor))
        for layer in model.encoder_layers: enc_x = layer(enc_x, src_mask)
            
    tgt_tokens = [1] # [BOS]
    for _ in range(max_len):
        tgt_tensor = torch.tensor([tgt_tokens], dtype=torch.long).to(device)
        tgt_mask = model.make_tgt_mask(tgt_tensor)
        
        with torch.no_grad():
            dec_x = model.positional_encoding(model.tgt_embedding(tgt_tensor))
            for layer in model.decoder_layers: dec_x = layer(dec_x, enc_x, src_mask, tgt_mask)
            next_token_logits = model.fc_out(dec_x[:, -1, :])
            predicted_token_id = torch.argmax(next_token_logits, dim=-1).item()
            
        tgt_tokens.append(predicted_token_id)
        if predicted_token_id == 2: break # [EOS]
            
    # ADD THIS LINE TO DEBUG:
    print(f"\n[DEBUG] Raw Token IDs Generated: {tgt_tokens}")
    print(f"[DEBUG] Decoded Raw Tokens: {[eng_tokenizer.inverse_vocab.get(i, '[UNK]') for i in tgt_tokens]}")
        
    return eng_tokenizer.decode(tgt_tokens)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading production files on device target: {device}...")
    
    # 1. Load the new production tokenizers
    with open('production_skt_tokenizer.pkl', 'rb') as f: skt_tokenizer = pickle.load(f)
    with open('production_eng_tokenizer.pkl', 'rb') as f: eng_tokenizer = pickle.load(f)
        
    # 2. MATCH THE SCALED HYPERPARAMETERS EXACTLY
    model = SanskritToEnglishTransformer(
        src_vocab_size=8000,   # Updated from 3000
        tgt_vocab_size=8000,   # Updated from 3000
        d_model=256, 
        n_heads=8, 
        d_ff=1024,             # Updated from 512
        n_layers=4,            # Updated from 3
        max_seq_len=64         # Updated from 32
    )
    
    # 3. Load the final production weights file
    model.load_state_dict(torch.load('production_sanskrit_transformer.pt', map_location=device))
    model.to(device)
    
    print("\n=======================================================")
    print("  Sanskrit-to-English Production LLM Local Terminal Engine")
    print("=======================================================")
    print("Type your Sanskrit sentence and press Enter. Enter 'q' to exit.\n")
    
    while True:
        user_sentence = input("Sanskrit Input ➔ ")
        if user_sentence.strip().lower() == 'q':
            print("Shutting down translation loops. Goodbye!")
            break
        if not user_sentence.strip():
            continue
            
        # Run local inference with max_len matching the new config bounds
        translation = local_translate(model, user_sentence, skt_tokenizer, eng_tokenizer, device, max_len=64)
        print(f"English Output ➔ {translation}\n")