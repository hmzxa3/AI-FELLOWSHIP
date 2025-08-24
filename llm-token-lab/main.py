from __future__ import annotations
import argparse, json, os, sys
from rich import print as rprint
from rich.table import Table
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()


from config import DEFAULT_PROVIDER, DEFAULT_MODELS, RESULTS_DIR, SAMPLES_DIR
from utils.llm_helpers import summarize, LLMResult, ProviderNotAvailable
from utils.tokenizer_helpers import compare_tokenizers, visualize_token_boundaries, tokenize_text, estimate_tokens_for_provider

def save_json(obj, name: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path



def generate_summary(text: str, provider: str = "gemini", model: str | None = None, system: str | None = None):
    """
    Generate a summary of the provided text using the specified provider (gemini, openai, mistral).
    Returns the summarized text (string).
    """
    try:
        result: LLMResult = summarize(
            text, provider=provider, model=model or DEFAULT_MODELS.get(provider), system=system
        )
        return result.output_text
    except Exception as e:
        return f"Error: {e}"


def cmd_summarize(args):
    text = args.text
    if args.file:
        text = open(args.file, "r", encoding="utf-8").read()

    if not (text and text.strip()):
        rprint("[red]Error:[/red] Empty input.")
        sys.exit(1)

    provider = args.provider or DEFAULT_PROVIDER
    model = args.model or DEFAULT_MODELS.get(provider)

    try:
        result: LLMResult = summarize(text, provider=provider, model=model, system=args.system)
    except ProviderNotAvailable as e:
        rprint(f"[red]Provider not available:[/red] {e}")
        sys.exit(2)
    except Exception as e:
        rprint(f"[red]LLM error:[/red] {e}")
        sys.exit(3)

    table = Table(title=f"Summary — {provider}:{model}")
    table.add_column("Field")
    table.add_column("Value", overflow="fold")
    for k, v in [
        ("Prompt tokens", str(result.prompt_tokens)),
        ("Completion tokens", str(result.completion_tokens)),
        ("Total tokens", str(result.total_tokens)),
        ("Est. cost (USD)", f"${result.cost_usd:.6f}"),
    ]:
        table.add_row(k, v)
    rprint(table)
    rprint("\n[bold]Output:[/bold]\n")
    rprint(result.output_text)

    out = {
        "provider": result.provider,
        "model": result.model,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "cost_usd": result.cost_usd,
        "output_text": result.output_text,
        "created_at": datetime.utcnow().isoformat()+"Z",
    }
    path = save_json(out, f"summary_{provider}_{model}_{int(datetime.utcnow().timestamp())}.json")
    rprint(f"\nSaved: [green]{path}[/green]")

def cmd_tokenize(args):
    text = args.text
    if args.file:
        try:
            text = open(args.file, "r", encoding="utf-8").read()
        except FileNotFoundError:
            rprint(f"[red]Error:[/red] File '{args.file}' not found.")
            sys.exit(1)
        except Exception as e:
            rprint(f"[red]Error reading file:[/red] {e}")
            sys.exit(1)

    if text is None:
        text = ""

    
    if not text.strip():
        rprint("[yellow]Warning:[/yellow] Empty input text provided.")

    families = args.families.split(",") if args.families else ("gpt2","bert","tiktoken","gemini")
    results = compare_tokenizers(text, families=families)

    
    table = Table(title=f"Tokenizer Comparison - '{text[:50]}{'...' if len(text) > 50 else ''}'")
    table.add_column("Family")
    table.add_column("# Tokens")
    table.add_column("Avg Len")
    table.add_column("Min Len")
    table.add_column("Max Len")
    table.add_column("Unique")
    table.add_column("Chars/Token")
    table.add_column("Status", overflow="fold")
    
    for fam, res in results.items():
        if "error" in res.stats:
            table.add_row(
                fam, "—", "—", "—", "—", "—", "—", 
                f"[red]Error: {res.stats['error']}[/red]"
            )
        else:
            status = "[green]✓[/green]" if res.n_tokens > 0 else "[yellow]Empty[/yellow]"
            table.add_row(
                fam,
                str(res.n_tokens),
                f"{res.stats['avg_token_len']:.2f}",
                str(res.stats['min_token_len']),
                str(res.stats['max_token_len']),
                str(res.stats['unique_tokens']),
                f"{res.stats['char_to_token_ratio']:.2f}",
                status
            )
    rprint(table)

   
    for fam, res in results.items():
        if "error" not in res.stats and res.token_frequencies:
            top_tokens = sorted(res.token_frequencies.items(), key=lambda x: x[1], reverse=True)[:3]
            if top_tokens:
                token_info = ", ".join([f"'{k}'({v})" for k, v in top_tokens])
                rprint(f"[dim]{fam}: Top tokens: {token_info}[/dim]")

    if args.visualize:
       
        for fam in families:
            if fam in results and "error" not in results[fam].stats:
                out_img = os.path.join(RESULTS_DIR, f"tokens_{fam}_{int(datetime.utcnow().timestamp())}.png")
                try:
                    path = visualize_token_boundaries(text, fam, out_img)
                    rprint(f"Saved {fam} token boundary image: [green]{path}[/green]")
                except Exception as e:
                    rprint(f"[yellow]{fam} visualization failed:[/yellow] {e}")

def cmd_cost(args):
    text = args.text or ""
    if args.file:
        text = open(args.file, "r", encoding="utf-8").read()
    toks = estimate_tokens_for_provider(args.provider, text)
    rprint(f"{args.provider} estimated tokens: {toks}")

def build_parser():
    p = argparse.ArgumentParser(description="LLM Token Lab — Summarization, Tokenization, and Cost Estimation")
    sub = p.add_subparsers(dest="cmd", required=True)

    # summarize
    sp = sub.add_parser("summarize", help="Summarize text with Gemini/OpenAI/Mistral")
    sp.add_argument("--provider", choices=["gemini","openai","mistral"], default=None)
    sp.add_argument("--model", default=None, help="Override model name.")
    sp.add_argument("--system", default=None, help="Optional system prompt.")
    group = sp.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Raw input text to summarize")
    group.add_argument("--file", help="Path to file containing text")
    sp.set_defaults(func=cmd_summarize)

    # tokenize
    tp = sub.add_parser("tokenize", help="Tokenize text across models and visualize")
    group2 = tp.add_mutually_exclusive_group(required=False)
    group2.add_argument("--text", help="Raw input text")
    group2.add_argument("--file", help="Path to file containing text")
    tp.add_argument("--families", help="Comma-separated families: gpt2,bert,tiktoken,gemini")
    tp.add_argument("--visualize", action="store_true", help="Save PNGs showing token boundaries for all families")
    tp.set_defaults(func=cmd_tokenize)

    # cost
    cp = sub.add_parser("cost", help="Estimate tokens (approx) for provider using tiktoken")
    cp.add_argument("--provider", choices=["gemini","openai","mistral"], required=True)
    group3 = cp.add_mutually_exclusive_group(required=False)
    group3.add_argument("--text", help="Raw input text")
    group3.add_argument("--file", help="Path to file")
    cp.set_defaults(func=cmd_cost)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
