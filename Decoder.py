"""State decoder: tries to rebuild the StateEncoder's input from its output z.

This is the second half of an autoencoder. The encoder squeezes a whole game state
into one vector z [B, d]; the decoder gets only z and has to reproduce the original
input. If it can, z must have kept the important information about the state, which
is what makes the encoder useful later.

    z [B, d] --> 44 slot tokens (a learned "slot id" + z) --L x Block--> per-slot heads
                                                                            |
             planets       [B, 44, 146]  the planet features of each slot   <+
             pmask_logit   [B, 44]       does this slot hold a real planet? <+
    z [B, d] --global MLP--> global [B, 20]

    encoder, decoder = StateEncoder(), StateDecoder()
    prediction = decoder(encoder(batch))                # batch from dataset.collate
    loss, parts = reconstruction_loss(prediction, batch)
"""

import torch
from torch import nn
from torch.nn import functional as F

from AI_stuff.features import GLOBAL_FEATS, N_SLOTS, PLANET_FEATS
from Encoder import D_MODEL, N_HEADS, N_LAYERS, Block, mlp


class StateDecoder(nn.Module):
    """Turns a state vector z back into planet tokens, a planet mask and the global token.

    The decoder has to produce 44 planet slots from one vector. Every slot starts as the
    same copy of z, plus a learned vector of its own (its "slot id") so the slots can
    tell each other apart. The slot tokens then pass through transformer Blocks, which
    let them share information so that, for example, two slots don't both describe the
    same planet. Finally a linear layer reads each slot's planet features from its token.

    The decoder is meant to have the same size as the encoder, so pass it the same
    d, n_layers and n_heads.
    """

    def __init__(self, d=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS):
        """
        Args:
            d: size of z, and of each slot token. Must match the encoder's d.
            n_layers: number of transformer Blocks.
            n_heads: attention heads per Block. d must be divisible by n_heads.
        """
        super().__init__()
        # One learned vector per slot, so slot 0 and slot 43 start out different.
        # Small random values at the start, like other learned embeddings.
        self.slot_ids = nn.Parameter(0.02 * torch.randn(N_SLOTS, d))
        self.z_to_slots = nn.Linear(d, d)        # what of z each slot starts with
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)

        self.planet_head = nn.Linear(d, PLANET_FEATS)    # slot token -> its 146 planet features
        self.exists_head = nn.Linear(d, 1)               # slot token -> logit "this slot is real"
        self.global_head = mlp(d, d, GLOBAL_FEATS)       # z -> the 20 global features

    def forward(self, z):
        """Predict the encoder's input from z.

        Args:
            z: [B, d], the output of StateEncoder.

        Returns:
            dict with
                "planets":     [B, 44, 146] predicted planet features for every slot.
                "pmask_logit": [B, 44] logits; above 0 means "this slot holds a real planet".
                "global":      [B, 20] predicted global features.
        """
        # Give every slot a copy of z, plus that slot's own id vector.
        slots = self.slot_ids + self.z_to_slots(z).unsqueeze(1)  # [44, d] + [B, 1, d] -> [B, 44, d]

        # All 44 slots are produced by the decoder, so none is padding (padding=None).
        for block in self.blocks:
            slots = block(slots, padding=None)  # shape: [B, 44, d]
        slots = self.norm(slots)  # shape: [B, 44, d]

        return {
            "planets": self.planet_head(slots),                    # [B, 44, 146]
            "pmask_logit": self.exists_head(slots).squeeze(-1),    # [B, 44]
            "global": self.global_head(z),                         # [B, 20]
        }


def reconstruction_loss(prediction, batch):
    """How far the decoder's prediction is from the encoder's real input.

    The loss has three parts, added together:
        planets  mean squared error on the planet features, counted only on real planets
                 (a padding slot's features are just zeros, so there is nothing to learn there)
        pmask    binary cross-entropy on which slots hold a real planet
        global   mean squared error on the global features

    Args:
        prediction: the dict returned by StateDecoder.forward.
        batch: the dict the encoder received ("planets", "pmask", "global"; other keys are ignored).

    Returns:
        loss: [] (a scalar tensor) to call .backward() on.
        parts: {"planets": float, "pmask": float, "global": float}, for printing.
    """
    pmask = batch["pmask"].bool()  # shape: [B, 44], True for real planets

    # Squared error of every planet feature, averaged over the 146 features -> one number per slot.
    planet_error = (prediction["planets"] - batch["planets"].float()).pow(2).mean(-1)  # [B, 44]
    # Average over the real planets only.
    planet_loss = planet_error[pmask].mean()

    pmask_loss = F.binary_cross_entropy_with_logits(prediction["pmask_logit"], pmask.float())
    global_loss = F.mse_loss(prediction["global"], batch["global"].float())

    loss = planet_loss + pmask_loss + global_loss
    parts = {"planets": planet_loss.item(), "pmask": pmask_loss.item(), "global": global_loss.item()}
    return loss, parts
