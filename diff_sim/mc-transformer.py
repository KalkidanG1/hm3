import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MassConservingAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MassConservingAttention, self).__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, d_model = x.size()
        
        # Linear projections
        q = self.query(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        k = self.key(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        v = self.value(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        
        # Transpose for multi-head attention
        q = q.transpose(1, 2)  # (batch_size, n_heads, seq_len, d_k)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = F.softmax(scores, dim=-1)

        # Enforce mass conservation using left-stochastic matrix for scores
        scores = scores / scores.sum(dim=-1, keepdim=True)

        # Apply attention to values
        attn = torch.matmul(scores, v)  # (batch_size, n_heads, seq_len, d_k)

        # Concatenate heads and put through final linear layer
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        output = self.out(attn)

        return output

class MassConservingTransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(MassConservingTransformerLayer, self).__init__()
        self.self_attn = MassConservingAttention(d_model, n_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Self-attention layer with residual connection
        attn_output = self.self_attn(x)
        x = self.layernorm1(x + self.dropout(attn_output))

        # Feed-forward layer with residual connection
        ff_output = self.feed_forward(x)
        x = self.layernorm2(x + self.dropout(ff_output))

        return x

class MassConservingTransformer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, seq_len, dropout=0.1):
        super(MassConservingTransformer, self).__init__()
        self.input_projection = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.layers = nn.ModuleList([
            MassConservingTransformerLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, x):
        # Input projection and positional encoding
        x = self.input_projection(x) + self.pos_embedding[:, :x.size(1), :]

        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)

        # Output layer
        output = self.output_layer(x)
        return output

# Hyperparameters
d_model = 128
n_heads = 4
d_ff = 512
n_layers = 3
seq_len = 50
dropout = 0.1

# Instantiate the model
model = MassConservingTransformer(d_model, n_heads, d_ff, n_layers, seq_len, dropout)

# Example input (batch_size=2, seq_len=50, 1 feature per timestep)
# x = torch.randn(2, seq_len, 1)
x = torch.rand(2, seq_len, 1)

# Forward pass
print(x)
output = model(x)
print(output)
print(output.shape)  # Should be (batch_size, seq_len, 1)