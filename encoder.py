"""State encoder over planet tokens (with the incoming-ships forecast) and one global token.

    planets [B, 44, 146] --planet MLP--> [B, 44, d] --+
                                                      +--> 45 tokens --L x (self-attention + MLP)--> pooling --> z [B, d]
    global  [B, 20]      --global MLP--> [B, 1, d] --+

Fleets are not inputs: what they will do is already in the planet tokens'
forecast blocks (features.py), so there is no fleet stream and no cross-attention.

Heads read z:
  win    logit that this player wins the game         (loss: binary cross-entropy)
  share  this player's share of all ships 50 turns on (loss: mean squared error)

    model = StateEncoder()
    out = model(batch)                  # batch from dataset.collate
    loss, parts = losses(out, batch)    # parts: {"win": ..., "share": ...} as floats
"""

import torch
from torch import nn
from torch.nn import functional as F

from AI_stuff.features import GLOBAL_FEATS, PLANET_FEATS

D_MODEL = 128
N_LAYERS = 3
N_HEADS = 4
MLP_RATIO = 2          # hidden size of each block's MLP = MLP_RATIO * d


def mlp(in_size, hidden_size, out_size):
    """A small two-layer network: Linear -> ReLU -> Linear.

    Args:
        in_size: size of the last dimension of the input.
        hidden_size: size of the hidden layer between the two linear layers.
        out_size: size of the last dimension of the output.

    Returns:
        An nn.Sequential that maps [..., in_size] -> [..., out_size]. Only the last
        dimension changes, so it can be applied to every token of a [B, N, in_size]
        tensor at once.
    """
    return nn.Sequential(nn.Linear(in_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, out_size))


class Block(nn.Module):
    """Pre-norm transformer block: x + attention(norm(x)), then x + mlp(norm(x)).

    The attention step lets every token look at every other (non-padding) token and mix
    in information from them; the MLP step then processes each token on its own. Both
    steps are added back onto x (residual connections), so the shape never changes.
    """

    def __init__(self, d, n_heads):
        """
        Args:
            d: size of each token vector. Must be divisible by n_heads.
            n_heads: number of attention heads; each head works on d / n_heads of the vector.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = mlp(d, MLP_RATIO * d, d)

    def forward(self, x, padding):
        """Run one round of self-attention and MLP over the tokens.

        Args:
            x: [B, N, d] token vectors.
            padding: [B, N] bool. True marks a padding token that the other tokens must not
                attend to. (Note: this is the opposite of pmask, where True means a real planet.)

        Returns:
            [B, N, d] updated token vectors. Padding tokens still get an output, but it is
            never used.
        """
        h = self.norm1(x)  # shape: [B, N, d]
        x = x + self.attn(h, h, h, key_padding_mask=padding, need_weights=False)[0]  # shape: [B, N, d]
        return x + self.mlp(self.norm2(x))  # shape: [B, N, d]


class StateEncoder(nn.Module):
    """Turns one player's view of a game state into a single vector z, plus two predictions.

    Each planet slot and the global features become a token of size d. The tokens pass
    through n_layers transformer Blocks so they can share information, then are pooled
    into z [B, d]. Two small heads read z: one predicts who wins, one predicts the ship
    share 50 turns later. Training on those targets is what teaches z to describe the state.
    """

    def __init__(self, d=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS):
        """
        Args:
            d: size of each token and of the output vector z.
            n_layers: number of transformer Blocks.
            n_heads: attention heads per Block. d must be divisible by n_heads.
        """
        super().__init__()
        self.planet_mlp = mlp(PLANET_FEATS, d, d)
        self.global_mlp = mlp(GLOBAL_FEATS, d, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Linear(2 * d, d)       # [global token, mean of planet tokens] -> z
        self.d = d
        
    def encode(self, batch):
        """Encode a batch of game states into one vector per state.

        Steps: turn each planet slot and the global features into d-sized tokens (45 per
        state: 1 global + 44 planets), run them through the Blocks with padded planet slots
        hidden, then join the global token with the average of the real planet tokens and
        project that back down to size d.

        Args:
            batch: dict with
                "planets": [B, 44, 146] float, planet features (zeros in padded slots).
                "pmask":   [B, 44] bool, True for real planets, False for padding.
                "global":  [B, 20] float, whole-game features.
                Other keys (such as the training targets) are ignored.

        Returns:
            z: [B, d], a summary of each state.
        """
        planets = self.planet_mlp(batch["planets"].float())              # [B, 44, d]
        glob = self.global_mlp(batch["global"].float()).unsqueeze(1)     # [B, 1, d]
        x = torch.cat([glob, planets], dim=1)                            # [B, 45, d]
        pmask = batch["pmask"].bool()  # shape: [B, 44] bool
        never_masked = torch.zeros_like(pmask[:, :1])                    # the global token
        padding = torch.cat([never_masked, ~pmask], dim=1)               # [B, 45]

        for block in self.blocks:
            x = block(x, padding)  # shape: [B, 45, d]
        x = self.norm(x)  # shape: [B, 45, d]

        # Pooling: the global token, and the mean over real planets.
        m = pmask.unsqueeze(-1).float()  # shape: [B, 44, 1]
        planet_mean = (x[:, 1:] * m).sum(1) / m.sum(1).clamp(min=1.0)    # [B, d]
        return self.pool(torch.cat([x[:, 0], planet_mean], dim=-1))      # [B, d]

    def forward(self, batch):
        """Encode the batch and apply both prediction heads.

        Args:
            batch: the same dict as `encode` takes (for example from dataset.collate).

        Returns:
                z: [B, d], the state summary from `encode`.
        """
        z = self.encode(batch)  # shape: [B, d]
        return z

