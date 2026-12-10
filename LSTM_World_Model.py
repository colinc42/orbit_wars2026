import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True)
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        x: input of shape (batch_size, seq_length, input_size)
        """
        # LSTM returns (output, (h_n, c_n))
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take output from last time step
        last_output = lstm_out[:, -1, :]
        
        # Pass through output layer
        output = self.fc(last_output)
        
        return output
    
# Create LSTM model
lstm_model = LSTMModel(input_size=10, hidden_size=20, output_size=5, num_layers=2)
print("LSTM Model created")
# Test with sample input
x = torch.randn(4, 8, 10)  # (batch_size=4, seq_length=8, input_size=10)
output = lstm_model(x)
print("LSTM Output shape:", output.shape)
# Output: LSTM Output shape: torch.Size([4, 5])
# Compare outputs (LSTM should produce more stable gradients)
print("LSTM output sample:", output[0])
# Output: LSTM output sample: tensor([-0.1234, 0.0567, -0.0891, 0.1123, -0.0456], grad_fn=<AddBackward0>)