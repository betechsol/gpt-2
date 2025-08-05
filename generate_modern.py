#!/usr/bin/env python3
"""
Modern GPT-2 text generation using Hugging Face transformers.
This works with TensorFlow 2.x and is much simpler to use.
"""

import argparse
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

def generate_text(model_name="gpt2", prompt="", max_length=100, num_samples=1, temperature=1.0):
    """
    Generate text using GPT-2 model from Hugging Face transformers.
    
    Args:
        model_name: GPT-2 model size ('gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl')
        prompt: Input text to continue (empty for unconditional generation)
        max_length: Maximum length of generated text
        num_samples: Number of samples to generate
        temperature: Sampling temperature (higher = more random)
    """
    
    # Load model and tokenizer
    print(f"Loading {model_name} model...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # Set pad token
    tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Generating {num_samples} sample(s)...")
    print("=" * 50)
    
    for i in range(num_samples):
        # Encode input
        if prompt:
            input_ids = tokenizer.encode(prompt, return_tensors='pt')
        else:
            # For unconditional generation, start with just the BOS token
            input_ids = torch.tensor([[tokenizer.bos_token_id]]) if tokenizer.bos_token_id else torch.tensor([[tokenizer.eos_token_id]])
        
        # Generate
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                num_return_sequences=1
            )
        
        # Decode and print
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"Sample {i + 1}:")
        print(generated_text)
        print("-" * 50)

def main():
    parser = argparse.ArgumentParser(description='Generate text using GPT-2')
    parser.add_argument('--model', default='gpt2', 
                       choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
                       help='GPT-2 model size')
    parser.add_argument('--prompt', default='', help='Input prompt (empty for unconditional)')
    parser.add_argument('--length', type=int, default=100, help='Maximum length')
    parser.add_argument('--samples', type=int, default=1, help='Number of samples')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    
    args = parser.parse_args()
    
    generate_text(
        model_name=args.model,
        prompt=args.prompt,
        max_length=args.length,
        num_samples=args.samples,
        temperature=args.temperature
    )

if __name__ == '__main__':
    main()
