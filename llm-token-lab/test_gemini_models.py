
"""
Test script to check available Gemini models and their supported methods.
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not found in environment variables")
    exit(1)

genai.configure(api_key=GEMINI_API_KEY)

try:
   
    print("Available Gemini models:")
    models = genai.list_models()
    
    for model in models:
        print(f"\nModel: {model.name}")
        print(f"  Display Name: {model.display_name}")
        print(f"  Description: {model.description}")
        print(f"  Supported Generation Methods: {model.supported_generation_methods}")
        print(f"  Input Token Limit: {model.input_token_limit}")
        print(f"  Output Token Limit: {model.output_token_limit}")
        
        if 'countTokens' in getattr(model, 'supported_generation_methods', []):
            print("  ✅ Supports countTokens method")
        else:
            print("  ❌ Does NOT support countTokens method")
            
    
    print("\n" + "="*50)
    print("Checking specifically for gemini-pro model...")
    
    gemini_pro_models = [m for m in models if 'gemini-pro' in m.name.lower()]
    
    if gemini_pro_models:
        for model in gemini_pro_models:
            print(f"\nFound gemini-pro model: {model.name}")
            print(f"Supported methods: {model.supported_generation_methods}")
            if 'countTokens' in model.supported_generation_methods:
                print("✅ This gemini-pro model supports countTokens")
            else:
                print("❌ This gemini-pro model does NOT support countTokens")
    else:
        print("No gemini-pro models found in the available models list")
        
except Exception as e:
    print(f"Error occurred: {e}")
    print(f"Error type: {type(e).__name__}")
