"""
Test script to verify Gemini tokenization works correctly after the fix.
"""

import os
from dotenv import load_dotenv
from utils.tokenizer_helpers import tokenize_text


load_dotenv()

def test_gemini_tokenization():
    """Test Gemini tokenization with a simple text sample."""
    
    test_text = "Hello, this is a test sentence for Gemini tokenization."
    
    try:
        print(f"Testing tokenization with text: '{test_text}'")
        result = tokenize_text(test_text, "gemini")
        
        print(f"✅ Tokenization successful!")
        print(f"   Model family: {result.model_family}")
        print(f"   Number of tokens: {result.n_tokens}")
        print(f"   Tokens: {result.tokens}")
        print(f"   Token IDs: {result.ids}")
        print(f"   Average token length: {result.stats['avg_token_len']:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Tokenization failed: {e}")
        return False

if __name__ == "__main__":
    success = test_gemini_tokenization()
    if success:
        print("\n🎉 Gemini tokenization is working correctly!")
    else:
        print("\n💥 Gemini tokenization still has issues.")
