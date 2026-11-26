import torch
from torch import nn

class SimpleSection(nn.module):
    def __init__(self, size):
        """
        Args:
            size: size of input and output vectors. 
        """
        super().__init__()
        self.lstm = nn.LSTM(size, size, 3, batch_first=True)
        self.final = nn.Linear(size, size)

    def forward(self, x, extra):
        __, h_n, __ = self.lstm(x) 
        return self.final(h_n[-1])
    

class Section(nn.Module):
    def __init__(self, size, extra_inputs):
        """
        Args:
            size: size of input and output vectors. 
        """
        super().__init__()
        self.lstm = nn.LSTM(size, size, 3)
        self.final = nn.Linear(size + extra_inputs, size)

    def forward(self, x, extra):
        __, h_n, __ = self.lstm(x) 
        return self.final(torch.cat(h_n[-1], extra, dim=1))

class Predictor(nn.Module):
    def __init__(self, encoder, stateMem):
        """
        Args:
            d: size of each token and of the output vector z.
            n_layers: number of transformer Blocks.
            n_heads: attention heads per Block. d must be divisible by n_heads.
        """
        super().__init__()
        self.encoder = encoder
        self.stateMem = stateMem
        d = encoder.d
        self.V1 = SimpleSection(d)
        self.V2 = Section(d, d)
        self.V3 = Section(d, 2*d)
        self.V4 = Section(d, 3*d)
        self.C1 = SimpleSection(d)
        self.C2 = Section(d, d)
        self.C3 = Section(d, d)

    def encodeFuture(self):
        # Use no grad here
        # For encoding future time steps during training.
        return 0

    def forward(self, batch):
        z = self.encoder(batch)
        self.currentStates = torch.cat([self.currentStates[1:], z], dim=0)
        x1 = self.V1(self.currentStates)
        x2 = self.V2(self.currentStates, x1)
        x3 = self.V3(self.currentStates, torch.cat([x1, x2], dim=1))
        x4 = self.V4(self.currentStates, torch.cat([x1, x2, x3], dim=1))

        return x1, x2, x3, x4

    def setBatchSize(self, batchSize):
        self.currentStates = torch.zeros(self.stateMem, batchSize, self.encoder.d)


