# Script Chain Health ML Internship Interview - Learnable Positional Encoding

## Problem Statement

This project addresses two key questions in Transformer architecture design:

1. **What are the issues with stacking self-attention layers with positional encoding?**
2. **Can you design a learnable positional encoding method using PyTorch?**

---

## Question 1: Issues with Stacking Self-Attention Layers with Positional Encoding

### Answer (Paragraph Format)

When designing deep architectures that stack multiple self-attention layers with positional encoding, several critical issues emerge. First, the positional encoding might get diluted by stacking many layers. Because the encoding is added only at the beginning, the subsequent linear and non-linear transformations make it difficult for later layers to distinguish the semantic features from the initial positional encoding. This can lead to a loss of positional awareness in the deeper parts of the architecture. Second, a common issue with deep architectures is vanishing or exploding gradients; updates to the learnable parameters of the positional encoding can become very small, making the model unable to learn meaningful positional dependencies.

---

## Question 2: Learnable Positional Encoding Implementation

### Solution Overview

I've designed a **LearnablePositionalEncoding** module that treats positional encodings as learnable parameters instead of fixed sinusoidal functions. This approach allows the model to optimize position representations based on the task data.

### Key Features

- **Learnable Parameters**: Positional encodings are `nn.Parameter` tensors initialized with He (Kaiming) initialization
- **Shape-Aware Broadcasting**: Automatically handles variable sequence lengths up to `max_len`
- **Dropout Regularization**: Includes dropout to prevent overfitting of position embeddings
- **Proof of Learning**: Includes a training loop demonstrating that gradients flow and parameters update

### Implementation

```python
class LearnablePositionalEncoding(nn.Module):
    """Learnable Positional Encoding module for Transformer."""

    def __init__(self, embd_dim, max_len=5000, dropout=0.1):
        super(LearnablePositionalEncoding, self).__init__()
        
        # Learnable positional encoding matrix
        self.pe = nn.Parameter(torch.zeros(1, max_len, embd_dim))
        nn.init.kaiming_normal_(self.pe, mode='fan_in', nonlinearity='relu')
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Args:
            x: Input embeddings [batch_size, seq_len, embd_dim]
        Returns:
            Embeddings + Positional Encodings
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)
```

---

## Project Setup with Make

This project uses a **Makefile** to automate environment setup and running tasks. Make provides a convenient way to manage project dependencies, testing, and execution with simple commands.

### Prerequisites

- **Python 3.12 or higher** - Check with `python3 --version`
- **pip** - Python package manager (comes with Python)
- **GNU Make** - Pre-installed on Linux/macOS
  - On Windows: Install via MinGW, WSL, or use `choco install make` (if using Chocolatey)
  - Ubuntu/Debian: `sudo apt-get install make`

### Quick Start (Recommended)

Run the complete setup with a single command:

```bash
make all
```

This automatically:
1. ✅ Creates a Python virtual environment (`torch_interview_venv`)
2. ✅ Installs all dependencies from `requirements.txt`
3. ✅ Runs the training proof demonstration
4. ✅ Executes all unit tests

**Expected output**: You'll see the training proof demonstrating parameter updates and all tests passing.

---

### Available Make Commands

| Command | What It Does |
|---------|-------------|
| `make all` | Create environment → Install dependencies → Run solution → Run tests |
| `make create` | Create a new Python virtual environment |
| `make install` | Install PyTorch, NumPy, and other dependencies |
| `make run` | Execute the learnable positional encoding demonstration |
| `make test` | Run unit tests to validate the implementation |
| `make clean` | Remove virtual environment and cached Python files |
| `make help` | Display all available commands |

---

### Step-by-Step Setup (Alternative)

If you prefer to run commands individually:

```bash
# Step 1: Create the virtual environment
make create

# Step 2: Install dependencies
make install

# Step 3: Run the solution
make run

# Step 4: Run unit tests
make test
```

Each step can be run independently after the initial setup.

---

## Project Structure

```
.
├── main.py                 # LearnablePositionalEncoding + training proof
├── test_main.py           # Unit tests (shape, sequence length, value changes)
├── requirements.txt       # Dependencies: torch, numpy
├── Makefile              # Automation for setup & testing
├── README.md             # This documentation file
└── torch_interview_venv/ # Virtual environment (created by make)
    └── lib/python3.12/site-packages/  # Installed packages
```

---

## Running the Solution

After setup, run the training demonstration:

```bash
make run
```

### Output Example

```
===== PROOF OF LEARNING (BACKPROP) =====
1. Initial PE values (First position):
tensor([-0.0234, 0.0156, -0.0198, 0.0412])

2. Loss Calculated: 0.526342

3. Gradients Computed Verification:
tensor([0.2145, -0.1823, 0.3012, -0.1567])

4. Updated PE values (After Step):
tensor([-0.2379, 0.2179, -0.3210, 0.1955])

CONCLUSION: Parameters have changed. Learnable Parameters are updating during training.
```

This demonstrates the complete optimization cycle:
- Initial PE values are recorded
- Loss is computed on dummy data
- Gradients are computed via backpropagation
- Optimizer step applies the gradients
- Final PE values show they've changed from learning

---

## Running Unit Tests

After setup, run all tests:

```bash
make test
```

### Test Suite

The test suite (`test_main.py`) includes:

1. **test_shape_integrity** - Verifies output shape matches input shape
2. **test_variable_sequence_lengths** - Tests handling of different sequence lengths
3. **test_values_changed** - Confirms positional encoding is actually applied

### Expected Output

```
Running shape integrity test...
Running variable sequence length test...
Testing short sequence length...
Testing max length sequence...
Running value change test...

Ran 3 tests in 0.045s
OK
```
