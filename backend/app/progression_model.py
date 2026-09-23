import torch
import torch.nn as nn

class CKDProgressionLSTM(nn.Module):
    def __init__(self, input_size=24, hidden_size=64, num_layers=2, output_size=1):
        super(CKDProgressionLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        
        # Fully connected layer for the final prediction
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, output_size),
            nn.Sigmoid() # Outputs a risk probability between 0 and 1
        )

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        # out[:, -1, :] gets the output of the last sequence step
        out = self.fc(out[:, -1, :])
        return out

# Singleton instance
LSTM_MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_progression_model():
    global LSTM_MODEL
    if LSTM_MODEL is None:
        LSTM_MODEL = CKDProgressionLSTM()
        # Using dummy weights since we don't have a longitudinal dataset to train on right now.
        LSTM_MODEL.to(DEVICE)
        LSTM_MODEL.eval()
    return LSTM_MODEL
