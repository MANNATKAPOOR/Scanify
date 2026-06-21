"""
main.py — CLI entry point for the Google Lens-like Image Analyzer.

Usage:
    python main.py <image_path>                    # Basic analysis
    python main.py <image_path> --json output.json # Export to JSON
    python main.py <image_path> --no-ocr           # Skip OCR
    python main.py <image_path> --no-vision        # Skip Vision AI
    python main.py                                 # Interactive mode
"""

import argparse
import sys
import os
import time

# Reconfigure stdout/stderr to UTF-8 to handle colored banners and unicode symbols in Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from colorama import Fore, Style, init as colorama_init

from analyzer import ImageAnalyzer

# Initialize colorama
colorama_init(autoreset=True)


def print_banner():
    """Print a fancy welcome banner."""
    from config import GEMINI_API_KEY
    
    is_gemini_active = GEMINI_API_KEY and GEMINI_API_KEY != "your_api_key_here"
    api_status = f"{Fore.GREEN}● ONLINE (Gemini AI active){Style.RESET_ALL}" if is_gemini_active else f"{Fore.YELLOW}○ LOCAL ONLY (Offline Mode){Style.RESET_ALL}"
    
    banner = f"""
{Fore.CYAN}{Style.BRIGHT}
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║    🔍  IMAGE ANALYZER — Google Lens Alternative          ║
║                                                          ║
║    ✨ OCR (Tesseract + EasyOCR)                          ║
║    🤖 AI Vision (Google Gemini)                          ║
║    📊 Object Detection, Keywords & Categorization        ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
{Style.RESET_ALL}  Status: {api_status}"""
    print(banner)
    if not is_gemini_active:
        print(f"  {Fore.YELLOW}💡 Note: Configure GEMINI_API_KEY in the .env file to enable high-end AI scene descriptions!{Style.RESET_ALL}\n")
    else:
        print()


def interactive_mode():
    """
    Run the analyzer in interactive mode.
    Prompts the user for an image path if none was provided as an argument.
    """
    print_banner()
    print(f"{Fore.YELLOW}No image path provided. Entering interactive mode...{Style.RESET_ALL}\n")

    while True:
        # Prompt for image path
        image_path = input(f"{Fore.GREEN}📷 Enter image path (or 'quit' to exit): {Style.RESET_ALL}").strip()

        # Handle quotes around path
        image_path = image_path.strip('"').strip("'")

        if image_path.lower() in ("quit", "exit", "q"):
            print(f"\n{Fore.CYAN}👋 Goodbye!{Style.RESET_ALL}")
            break

        if not image_path:
            print(f"{Fore.RED}  Please enter a valid image path.{Style.RESET_ALL}\n")
            continue

        # Ask about JSON export
        json_path = input(f"{Fore.GREEN}💾 Export to JSON? (enter path or press Enter to skip): {Style.RESET_ALL}").strip()
        json_path = json_path.strip('"').strip("'") if json_path else None

        # Run analysis
        analyzer = ImageAnalyzer()
        start_time = time.time()
        results = analyzer.analyze(image_path)
        elapsed = time.time() - start_time

        # Display results
        analyzer.display_results(results)
        print(f"  ⏱️  Analysis completed in {elapsed:.1f} seconds.\n")

        # Export to JSON if requested
        if json_path:
            analyzer.export_json(results, json_path)

        print(f"{'─'*60}\n")


def main():
    """Main entry point — handles CLI arguments or launches interactive mode."""

    # ── Parse command-line arguments ───────────────────────────────────
    parser = argparse.ArgumentParser(
        description="🔍 Image Analyzer — A Google Lens-like tool for Python",
        epilog="Example: python main.py photo.jpg --json results.json",
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Path to the image file to analyze",
    )

    parser.add_argument(
        "--json",
        metavar="OUTPUT",
        help="Export results to a JSON file",
    )

    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip OCR text extraction",
    )

    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip Gemini Vision AI analysis",
    )

    args = parser.parse_args()

    # ── No image argument → interactive mode ───────────────────────────
    if not args.image:
        interactive_mode()
        return

    # ── CLI mode ───────────────────────────────────────────────────────
    print_banner()

    analyzer = ImageAnalyzer()
    start_time = time.time()

    results = analyzer.analyze(
        args.image,
        skip_ocr=args.no_ocr,
        skip_vision=args.no_vision,
    )

    elapsed = time.time() - start_time

    # Display results
    analyzer.display_results(results)
    print(f"  ⏱️  Analysis completed in {elapsed:.1f} seconds.\n")

    # Export to JSON if requested
    if args.json:
        analyzer.export_json(results, args.json)


if __name__ == "__main__":
    main()
