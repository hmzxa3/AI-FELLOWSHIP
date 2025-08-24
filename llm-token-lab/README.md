# Advanced LLM Token Analyzer

## Project Description
Advanced LLM Token Analyzer is a comprehensive Python-based toolkit for text analysis, summarization, tokenization, and cost optimization across multiple LLM providers including Gemini, OpenAI, and Mistral. This enhanced version provides advanced features for developers and researchers working with large language models.

## Key Features
- **Intelligent Summarization**: Generate concise summaries using state-of-the-art LLM providers with customizable parameters
- **Advanced Tokenization**: Compare and analyze tokenization patterns across multiple model families
- **Cost Optimization**: Estimate and optimize processing costs with detailed breakdowns
- **Visual Analytics**: Generate visual representations of token boundaries and distributions
- **Multi-Provider Support**: Seamlessly switch between Gemini, OpenAI, and Mistral APIs

## Requirements
To run this project, you need to install the following dependencies:

```bash
pip install -r requirements.txt
```

### Core Dependencies
- `python-dotenv`: For loading environment variables.
- `requests`: For making HTTP requests.
- `tenacity`: For retrying failed requests.

### LLM SDKs
- `openai`: OpenAI's API for LLMs.
- `google-generativeai`: Google's generative AI API.
- `mistralai`: Mistral's API for LLMs.

### NLP & Tokenization
- `transformers`: Hugging Face's Transformers library.
- `tokenizers`: Tokenization library for NLP.
- `tiktoken`: Tokenization library for OpenAI models.

### CLI/Visualization
- `rich`: For rich text formatting in the terminal.
- `matplotlib`: For creating visualizations.



