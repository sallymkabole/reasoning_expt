#!/usr/bin/env python3
"""
extract_chw_rules.py

Scan a clinical guideline PDF (e.g. a diabetes/hypertension management guide)
and extract rule-shaped statements ("if <measurable condition/threshold> then
<action>") that are appropriate for a Community Health Worker (CHW) scope of
practice.

This is a semantic extraction task -- regex alone can't reliably tell "refer
to a facility" (CHW-appropriate) from "start Metformin 500mg" (out of scope),
so the script uses a local Ollama model to do the actual reading/classification,
chunked page-by-page so every extracted rule can be traced back to a page
number. The script handles: PDF -> text, chunking, prompting, JSON parsing/
validation, retries, and writing a single consolidated output file.

Setup
-----
    pip install pdfplumber requests --break-system-packages

    ollama serve                 # if not already running
    ollama pull llama3.1         # or qwen2.5, mistral-nemo, etc.

Usage
-----
    python3 txt_process.py --pdf "/src_docs/diabetes_guide_ke.pdf" \
        --output chw_rules.json --model aya-expanse

    # multiple models: each gets its own output file (model name inserted
    # before the extension, e.g. chw_rules.llama3.1.json, chw_rules.qwen2.5.json)
    python3 txt_process.py --pdf guide.pdf --output chw_rules.json \
        --model llama3.1 qwen2.5:14b mistral-nemo

    # tune chunk size (pages per LLM call) or host if needed
    python3 extract_chw_rules.py --pdf guide.pdf --pages-per-chunk 2 \
        --model qwen2.5:14b --host http://localhost:11434

Output
------
One JSON file per model (see naming above):

{
  "source_file": "...",
  "generated_at": "...",
  "model": "...",
  "candidate_rules": [ {condition, action, rule_type, source_quote,
                         source_location}, ... ],
  "stateful_flagged": [ same schema, rule_type == "stateful_excluded", ... ],
  "chunks_processed": N,
  "chunks_failed": [page ranges that errored after retries]
}
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

try:
    import pdfplumber
except ImportError:
    sys.exit("Missing dependency: pip install pdfplumber --break-system-packages")

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests --break-system-packages")

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("Missing dependency: pip install tqdm --break-system-packages")


VALID_RULE_TYPES = {
    "screening_trigger",
    "threshold_flagging",
    "emergency_referral",
    "lifestyle_counseling",
    "adherence_check",
    "stateful_excluded",
}

SYSTEM_PROMPT = """You are a careful clinical-text extraction assistant. You will be given \
one excerpt (a small page range) from a hypertension / type 2 diabetes management guide. \
Scan ONLY this excerpt for rule-shaped statements relevant to hypertension and type 2 \
diabetes management, defined as any statement pairing a measurable clinical condition or \
threshold (e.g. a blood pressure or glucose value, an age, a symptom, or a risk factor) \
with an explicit action (e.g. screen, refer, counsel, flag, transfer, treat within scope).

Restrict extraction to content appropriate for a Community Health Worker (CHW) -- someone \
without formal clinical training who can measure values, ask screening questions, and refer, \
but who does NOT prescribe medication, select drug classes, titrate doses, or make \
differential diagnoses. Exclude any statement whose action requires clinical judgment beyond \
this scope (e.g. "start Metformin 500mg," "increase Enalapril to 10mg") -- do not output \
these at all, not even as stateful_excluded.

Separately flag (but do not discard) any statement that depends on tracking information \
across multiple visits or time (e.g. dose titration schedules, "if no improvement after 3 \
months") -- but ONLY if that statement would otherwise be CHW-appropriate. Mark these with \
rule_type "stateful_excluded" rather than one of the other rule_type values, and put them in \
the stateful_flagged list, not the main candidate list.

Do not infer, generalize, combine statements, or paraphrase beyond what is explicitly stated \
in the source text. source_quote must be an exact substring of the provided excerpt.

For each extracted candidate rule, output an object with exactly these fields:
{
  "condition": "<the measurable condition/threshold>",
  "action": "<the resulting action, in CHW-appropriate terms>",
  "rule_type": "<one of: screening_trigger, threshold_flagging, emergency_referral, lifestyle_counseling, adherence_check, stateful_excluded>",
  "source_quote": "<the exact sentence(s) it was extracted from>",
  "source_location": "<section/page reference if available>"
}

Respond with ONLY a single JSON object of this exact shape (no prose, no markdown fences):
{
  "candidate_rules": [ ... non-stateful rule objects ... ],
  "stateful_flagged": [ ... stateful_excluded rule objects ... ]
}

If the excerpt contains no qualifying statements, return {"candidate_rules": [], "stateful_flagged": []}.
"""


def extract_pages(pdf_path):
    """Return list of (page_number, text) for every page, 1-indexed."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append((i, text))
    return pages


def chunk_pages(pages, pages_per_chunk):
    """Group (page_num, text) tuples into chunks, dropping empty pages but
    preserving the true page numbers for citation."""
    chunks = []
    current = []
    for page_num, text in pages:
        if not text.strip():
            continue
        current.append((page_num, text))
        if len(current) >= pages_per_chunk:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def format_chunk_text(chunk):
    parts = []
    for page_num, text in chunk:
        parts.append(f"--- PAGE {page_num} ---\n{text}")
    return "\n\n".join(parts)


def extract_json_object(raw_text):
    """should return raw JSON, but strip markdown fences / stray prose
    defensively and pull out the first balanced {...} object."""
    text = raw_text.strip()
    text = re.sub(r"^```(json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response")

    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unbalanced JSON object in response")


def build_output_path(base_output, model):
    """Insert a filesystem-safe model tag before the output file's extension
    so each model writes to its own file, e.g. chw_rules.json ->
    chw_rules.llama3.1.json."""
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    root, ext = os.path.splitext(base_output)
    if not ext:
        ext = ".json"
    return f"{root}.{safe_model}{ext}"


def validate_rule(rule):
    required = {"condition", "action", "rule_type", "source_quote", "source_location"}
    if not required.issubset(rule.keys()):
        return False
    if rule["rule_type"] not in VALID_RULE_TYPES:
        return False
    return True


def call_ollama_for_chunk(host, model, chunk, page_range_label, max_retries=3, timeout=300):
    chunk_text = format_chunk_text(chunk)
    user_prompt = (
        f"Excerpt covers pages {page_range_label} of the source document.\n\n"
        f"{chunk_text}"
    )

    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("message", {}).get("content", "")
            parsed = extract_json_object(raw)
            candidates = [
                r for r in parsed.get("candidate_rules", []) if validate_rule(r)
            ]
            stateful = [
                r for r in parsed.get("stateful_flagged", []) if validate_rule(r)
            ]
            return candidates, stateful
        except Exception as e:  # noqa: BLE001 - want to retry on any failure
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(
        f"Failed to process pages {page_range_label} after {max_retries} attempts: {last_err}"
    )


def check_model_available(host, model):
    try:
        ping = requests.get(f"{host.rstrip('/')}/api/tags", timeout=5)
        ping.raise_for_status()
        available = [m["name"] for m in ping.json().get("models", [])]
        if available and not any(model in m or m in model for m in available):
            print(f"WARNING: model '{model}' not found in `ollama list` output: {available}")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not reach Ollama at {host}: {e}\nIs `ollama serve` running?")


def process_model(host, model, chunks, timeout, output_path, pdf_path):
    all_candidates = []
    all_stateful = []
    failed_ranges = []

    progress = tqdm(chunks, desc=model, unit="chunk")
    for chunk in progress:
        page_nums = [p for p, _ in chunk]
        page_range_label = (
            f"{page_nums[0]}-{page_nums[-1]}" if len(page_nums) > 1 else str(page_nums[0])
        )
        progress.set_postfix_str(f"pages {page_range_label}")
        try:
            candidates, stateful = call_ollama_for_chunk(
                host, model, chunk, page_range_label, timeout=timeout
            )
            all_candidates.extend(candidates)
            all_stateful.extend(stateful)
        except RuntimeError as e:
            tqdm.write(f"[{model}] FAILED pages {page_range_label}: {e}")
            failed_ranges.append(page_range_label)

    output = {
        "source_file": pdf_path,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "candidate_rules": all_candidates,
        "stateful_flagged": all_stateful,
        "chunks_processed": len(chunks) - len(failed_ranges),
        "chunks_failed": failed_ranges,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[{model}] Done. {len(all_candidates)} candidate rules, "
          f"{len(all_stateful)} stateful-excluded rules flagged.")
    if failed_ranges:
        print(f"[{model}] WARNING: {len(failed_ranges)} chunk(s) failed: {failed_ranges}")
    print(f"[{model}] Output written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Path to the source PDF")
    parser.add_argument("--output", default="chw_rules.json", help="Output JSON path")
    parser.add_argument(
        "--model",
        nargs="+",
        default=["llama3.1"],
        help="One or more Ollama model tags to use (must be pulled already). "
             "Each model writes its own output file, named by inserting the "
             "model tag before the output file's extension.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama server URL (default http://localhost:11434)",
    )
    parser.add_argument(
        "--pages-per-chunk",
        type=int,
        default=2,
        help="How many PDF pages to send per LLM call (default 2; local models "
             "generally handle shorter contexts more reliably than hosted ones)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-request timeout in seconds (default 300; local inference can be slow)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        sys.exit(f"PDF not found: {args.pdf}")

    for model in args.model:
        check_model_available(args.host, model)

    print(f"Extracting text from: {args.pdf}")
    pages = extract_pages(args.pdf)
    print(f"  {len(pages)} pages read")

    chunks = chunk_pages(pages, args.pages_per_chunk)
    print(f"  {len(chunks)} chunks to process ({args.pages_per_chunk} pages/chunk)")

    for model in args.model:
        output_path = build_output_path(args.output, model)
        process_model(args.host, model, chunks, args.timeout, output_path, args.pdf)


if __name__ == "__main__":
    main()