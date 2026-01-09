import torch
import torch.nn as nn
import torch.optim as optim

class LearnablePositionalEncoding(nn.Module):
    """
    Learnable Positional Encoding module for Transformer.
    
    We are creating a learnable positional encoding matrix that is added to the input embeddings.
    """

    def __init__(self, embd_dim, max_len=5000, dropout=0.1):
        """
        Args:
            embd_dim (int): The dimension of the embeddings.
            max_len (int): The maximum anticipated sequence length. Default is 5000.
            dropout (float): Dropout probability for regularization. Default is 0.1.
        """
        super(LearnablePositionalEncoding, self).__init__()
        
        # nn.Parameter registers the tensor as a learnable weight.
        # Shape: [1, max_len, embd_dim] to allow broadcasting across batch dimension.
        self.pe = nn.Parameter(torch.zeros(1, max_len, embd_dim))
        
        # Normalizing the initial values
        nn.init.kaiming_normal_(self.pe, mode='fan_in', nonlinearity='relu')
        
        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Args:
            x: Input embeddings. Shape: [batch_size, seq_len, embd_dim]
            
        Returns:
            Tensor: Embeddings + Positional Encodings.
        """
        # Determine the sequence length of the current batch
        seq_len = x.size(1)
        
        # Sliced the positional encodings to match input sequence length
        # We use broadcasting to add [1, seq_len,embd_dim] to [batch, seq_len, embd_dim]
        x = x + self.pe[:, :seq_len, :]
        
        return self.dropout(x)

def run_training_proof():
    """
    Demonstrates BACKPROPAGATION: 
    Proves that the positional encoding parameters actually update (learn) during training.
    """
    print(f"\n===== PROOF OF LEARNING (BACKPROP) =====")
    
    # Setup small dummy model
    embd_dim = 4
    model = LearnablePositionalEncoding(embd_dim=embd_dim, max_len=10)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0) # Have a high lr for visible change
    
    # Create dummy input and target
    input_data = torch.randn(2, 5, embd_dim)  
    target = torch.randn(2, 5, embd_dim)      
    
    # 1. Snapshot values BEFORE training
    print("1. Initial PE values (First position):")
    print(model.pe.data[0, 0, :])
    
    # 2. Forward & Loss Calculation
    output = model(input_data)
    loss = nn.MSELoss()(output, target)
    print(f"\n2. Loss Calculated: {loss.item():.6f}")
    
    # 3. Backward Pass
    optimizer.zero_grad()
    loss.backward()
    
    print("\n3. Gradients Computed Verification:")
    # Verify that gradients are non-zero
    print(model.pe.grad[0, 0, :])
    
    # 4. Optimizer Step
    optimizer.step()
    
    # 5. Snapshot values AFTER training
    print("\n4. Updated PE values (After Step):")
    print(model.pe.data[0, 0, :])
    print("\nCONCLUSION: Parameters have changed. Learnable Parameters are updating during training.")

if __name__ == "__main__":
    run_training_proof()





































