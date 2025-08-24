import streamlit as st
import main
from utils.token_counter import count_tokens, get_token_stats
from utils.tokenizer_helpers import compare_tokenizers, visualize_token_boundaries
import tempfile
import os

# Custom CSS for modern styling
st.set_page_config(page_title="LLM Token Lab", layout="wide", page_icon="🔬")

# Inject custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stButton>button {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    .stButton>button:hover {
        background: linear-gradient(45deg, #5a67d8 0%, #6b46c1 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Header with improved styling
st.markdown('<h1 class="main-header">🔬 LLM Token Lab</h1>', unsafe_allow_html=True)
st.markdown("### Advanced Tokenization Analysis & Text Summarization Tool")

# Sidebar for navigation with icons
page = st.sidebar.selectbox("Choose Page", 
    ["🔍 Token Analysis", "📝 Text Summarization"])

# Add a help section for better user guidance
st.sidebar.markdown("### Help")
st.sidebar.info("Use the **Token Analysis** page to analyze text tokenization and compare models. Use the **Text Summarization** page to generate summaries of your text.")

if page == "🔍 Token Analysis":
    st.header("🔍 Token Analysis")
    st.markdown("Analyze how different tokenization models process your text and compare their tokenization patterns.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        text_input = st.text_area("Enter text to analyze:", height=150, 
                                 placeholder="Paste text here to analyze tokenization...",
                                 help="Enter any text to see how different tokenizers break it down into tokens")
        
        # File upload option
        uploaded_file = st.file_uploader("Or upload a text file", type=["txt", "md"],
                                       help="Upload a text file for analysis (supports .txt and .md files)")
        if uploaded_file:
            text_input = uploaded_file.getvalue().decode("utf-8")
        
    with col2:
        models = st.multiselect(
            "Select models to compare:",
            ["gpt2", "bert", "tiktoken", "gemini"],
            default=["tiktoken", "gemini"],
            help="Choose which tokenization models to compare"
        )
        
        visualize = st.checkbox("Generate visualization", value=True,
                              help="Generate visual representations of token boundaries")
        
        st.info("💡 **Tip**: Different models use different tokenization strategies. Compare them to understand tokenization patterns!")
    
    if st.button("Analyze Tokens", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text to analyze!")
        else:
            with st.spinner("Analyzing tokenization..."):
                try:
                    # Compare tokenizers
                    results = compare_tokenizers(text_input, models)
                    
                    st.subheader("Tokenization Results")
                    
                    cols = st.columns(len(models))
                    for i, (model, result) in enumerate(results.items()):
                        with cols[i]:
                            if "error" in result.stats:
                                st.error(f"{model.upper()} Error")
                                st.write(result.stats["error"])
                            else:
                                st.metric(f"{model.upper()} Tokens", result.n_tokens)
                                st.caption(f"Avg length: {result.stats['avg_token_len']:.2f} chars")
                                st.caption(f"Unique: {result.stats['unique_tokens']}")
                    
                    st.subheader("Detailed Statistics")
                    for model, result in results.items():
                        if "error" not in result.stats:
                            with st.expander(f"{model.upper()} Details"):
                                st.json(result.stats)
                    
                    if visualize:
                        st.subheader("Token Visualizations")
                        for model in models:
                            if model in results and "error" not in results[model].stats:
                                try:
                                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                                        visualize_token_boundaries(text_input, model, tmp.name)
                                        st.image(tmp.name, caption=f"{model.upper()} Token Boundaries")
                                        os.unlink(tmp.name)
                                except Exception as e:
                                    st.error(f"Visualization failed for {model}: {e}")
                
                except Exception as e:
                    st.error(f"Analysis failed: {e}")

elif page == "📝 Text Summarization":
    st.header("📝 Text Summarization")
    st.markdown("Generate concise summaries of your text using advanced language models.")
    
    text = st.text_area("Enter text to summarize:", height=200,
                       placeholder="Paste text here to generate a summary...",
                       help="Enter the text you want to summarize. Longer texts will produce more comprehensive summaries.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        provider = st.selectbox("Choose Provider", ["gemini", "openai", "mistral"],
                              help="Select which AI provider to use for summarization")
    
    with col2:
        advanced = st.checkbox("Advanced Options", help="Enable additional customization options")
        if advanced:
            system_prompt = st.text_input("System Prompt (optional)", 
                                        placeholder="Optional instructions for the model",
                                        help="Provide specific instructions to guide the summarization process")
            
        st.info("💡 **Tip**: For best results, provide clear and well-structured text. Advanced options allow for custom instructions.")
    
    if st.button("Generate Summary", type="primary"):
        if not text.strip():
            st.warning("Please enter some text to summarize!")
        else:
            with st.spinner("Generating summary..."):
                try:
                  
                    token_stats = get_token_stats(text, "tiktoken")
                    st.metric("Estimated Tokens", token_stats["total_tokens"])
                    
                  
                    summary = main.summarize_text(
                        text, 
                        provider=provider,
                        system=system_prompt if advanced else None
                    )
                    
                    st.subheader("Summary")
                    st.write(summary)
                    
                   
                    summary_tokens = count_tokens(summary, "tiktoken")
                    st.metric("Summary Tokens", summary_tokens)
                    
                except Exception as e:
                    st.error(f"Summarization failed: {e}")
