import unittest
import torch
from main import LearnablePositionalEncoding

class TestPositionalEncoding(unittest.TestCase):
    
    def setUp(self):
        """Set up common parameters for tests."""
        self.embd_dim = 32
        self.max_len = 100
        self.model = LearnablePositionalEncoding(embd_dim=self.embd_dim, max_len=self.max_len)

    def test_shape_integrity(self):
        """
        Test if the output shape matches the input shape exactly.
        Crucial for ensuring the residual connection (x + pe) works.
        """
        print("\nRunning shape integrity test...")
        batch_size = 32
        seq_len = 10
        
        dummy_input = torch.randn(batch_size, seq_len, self.embd_dim)
        output = self.model(dummy_input)
        
        self.assertEqual(output.shape, dummy_input.shape, 
                         f"Shape mismatch! Expected {dummy_input.shape}, got {output.shape}")

    def test_variable_sequence_lengths(self):
        """
        Test if the model handles different sequence lengths correctly
        (via broadcasting/slicing).
        """
        print("\nRunning variable sequence length test...")
        # Case 1: Short sequence
        print("Testing short sequence length...")
        short_input = torch.randn(5, 5, self.embd_dim)
        output_short = self.model(short_input)
        self.assertEqual(output_short.shape, short_input.shape)
        
        # Case 2: Max length sequence
        print("Testing max length sequence...")
        max_input = torch.randn(5, self.max_len, self.embd_dim)
        output_max = self.model(max_input)
        self.assertEqual(output_max.shape, max_input.shape)

    def test_values_changed(self):
        """
        Test that the output is actually different from the input 
        (proving something was added).
        """
        print("\nRunning value change test...")
        dummy_input = torch.randn(10, 10, self.embd_dim)
        output = self.model(dummy_input)
        
        # The output should NOT equal the input (unless PE is all zeros, which it isn't)
        self.assertFalse(torch.equal(output, dummy_input), 
                         "Output equals Input. Positional Encoding was not added!")

if __name__ == '__main__':
    unittest.main(verbosity=2)