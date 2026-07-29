"""
brand_read_test.py

Interactive / CLI test harness for brand_read_v2.

Lets you pass a single image URL (and optional title) and prints the
matching result without writing to SQL or the CSV log.

Usage:
    # 1. Pass URL on the command line
    python brand_read_test.py "https://example.com/image.jpg"

    # 2. Pass URL + title
    python brand_read_test.py "https://example.com/image.jpg" --title "Hershey Kisses Milk Chocolate 10oz"

    # 3. No args -> interactive prompt
    python brand_read_test.py
"""

import argparse
import time

import pandas as pd

from brand_read_v2 import (
    CSV_PATH,
    MATCH_THRESHOLD,
    TITLE_MATCH_THRESHOLD,
    NO_BRAND_SENTINEL,
    UNREADABLE_SENTINEL,
    check_url_accessibility,
    get_brand_from_image,
    extract_brand_from_title_with_ai,
    is_no_brand_response,
    match_from_title,
    normalize_text,
    _select_hybrid_title_candidate,
    _find_exact_match,
    _find_title_candidates_from_ai,
    _select_best_title_candidate,
)
from rapidfuzz import process, fuzz


def test_single_url(image_url, title="", csv_path=CSV_PATH, threshold=MATCH_THRESHOLD):
    """Run the same matching logic as match_and_advise but print-only (no SQL/CSV)."""
    print(f"\n{'=' * 60}")
    print(f"Image URL : {image_url}")
    print(f"Title     : {title or '(none)'}")
    print(f"{'=' * 60}")

    # Load brand list
    print("\n[1/5] Loading brand list...")
    df = pd.read_csv(csv_path, dtype=str,on_bad_lines='skip',encoding='latin-1')
    choices = df["brand_nm"].dropna().unique().tolist()
    normalized_index = [(normalize_text(c), c) for c in choices]
    print(f"      Loaded {len(choices)} brands from {csv_path}")

    start_time = time.time()

    # 1. URL accessibility
    print("\n[2/5] Checking URL accessibility...")
    if not check_url_accessibility(image_url):
        print("      FAILED: URL not accessible or unsafe scheme.")
        _run_ai_title_fallback(title, choices, extracted="Error: Image URL not accessible or broken", prefix="URL_ERROR", start_time=start_time)
        return
    print("      OK")

    # 2. Extract brand from image
    print("\n[3/5] Calling OpenAI vision...")
    extracted_brand = get_brand_from_image(image_url)
    print(f"      Extracted: {extracted_brand!r}")

    # 3. Extraction error -> title fallback
    if extracted_brand.startswith("Error:"):
        print("\n[4/5] Extraction error -> trying title fallback...")
        _run_ai_title_fallback(title, choices, extracted=extracted_brand, prefix="EXTRACTION_ERROR", start_time=start_time)
        return

    # 3a. No brand mentioned in image -> try AI title extraction.
    if is_no_brand_response(extracted_brand):
        print("\n[4/5] No brand mentioned in image -> trying AI title extraction...")
        ai_title_brand = extract_brand_from_title_with_ai(title)
        print(f"      AI extracted from title: {ai_title_brand!r}")
        
        if ai_title_brand and not ai_title_brand.startswith("Error:") and "no brand" not in ai_title_brand.lower():
            exact_match = _find_exact_match(ai_title_brand, choices)
            if exact_match is not None:
                advice = f"No brand in image; AI title extraction: {ai_title_brand} (exact match)"
                _print_summary(extracted_brand, exact_match, 100.0, advice, start_time)
            else:
                    norm_ai_title = normalize_text(ai_title_brand)
                    filtered_title_candidates = [
                        c for c in choices if norm_ai_title in normalize_text(c)
                    ]
                    if filtered_title_candidates:
                        best_candidate, best_title_score = _select_best_title_candidate(
                            title,
                            filtered_title_candidates,
                        )
                        if best_candidate is not None and best_title_score >= MATCH_THRESHOLD:
                            advice = f"No brand in image; AI title extraction + title match: {ai_title_brand} -> {best_candidate} ({best_title_score:.2f}%)"
                            _print_summary(extracted_brand, best_candidate, best_title_score, advice, start_time)
                            return
                    result = process.extractOne(
                        ai_title_brand,
                        choices,
                        processor=normalize_text,
                        scorer=fuzz.token_set_ratio,
                    )
                    if result is not None:
                        match_value, score, _ = result
                        if score >= MATCH_THRESHOLD:
                            advice = f"No brand in image; AI title extraction: {ai_title_brand} -> {match_value} ({score:.2f}%)"
                        else:
                            advice = f"No brand in image; AI title extraction found weak match: {ai_title_brand} -> {match_value} ({score:.2f}%)"
                        _print_summary(extracted_brand, match_value, score, advice, start_time)
                    else:
                        advice = f"No brand in image; AI title extraction: {ai_title_brand} (no CSV match)"
                        _print_summary(extracted_brand, "None", 0, advice, start_time)
        else:
            advice = "No brand mentioned in image; title AI extraction failed."
            _print_summary(extracted_brand, "None", 0, advice, start_time)
        return

    # 3b. Unreadable sentinel -> title fallback
    stripped = extracted_brand.strip()
    if (not stripped) or stripped.lower() == UNREADABLE_SENTINEL:
        print("\n[4/5] Image unreadable -> trying title fallback...")
        displayed_extracted = extracted_brand or UNREADABLE_SENTINEL
        title_brand, title_score = match_from_title(title, normalized_index)
        if title_brand:
            advice = f"Image unreadable; title fallback matched: {title_brand} ({title_score:.2f}%)"
            _print_summary(displayed_extracted, title_brand, title_score, advice, start_time)
        else:
            advice = "No readable brand text in image; title fallback found no match."
            _print_summary(displayed_extracted, "None", 0, advice, start_time)
        return

    # 4. Anchor filtering
    
    print("\n[4/5] Anchor-filtering brand list...")
    clean_extracted = normalize_text(extracted_brand)
    tokens = clean_extracted.split()
    filtered_choices = []
    core_brand = ""
    if tokens:
        if len(tokens) >= 2:
            core_brand = " ".join(tokens[:2])
            filtered_choices = [orig for norm, orig in normalized_index if core_brand in norm]
        if not filtered_choices:
            core_brand = tokens[0]
            filtered_choices = [orig for norm, orig in normalized_index if core_brand in norm]
    print(f"      Anchor: {core_brand!r}  -> {len(filtered_choices)} candidates")

    # 5. Fuzzy match
    print("\n[5/5] Fuzzy matching...")
    if not filtered_choices:
        match_value, score = "None", 0
    else:
        exact_match = _find_exact_match(extracted_brand, filtered_choices)
        if exact_match is not None:
            match_value, score = exact_match, 100.0
        else:
            result = process.extractOne(
                extracted_brand,
                filtered_choices,
                processor=normalize_text,
                scorer=fuzz.token_set_ratio,
            )
            match_value, score, _ = result

    # Decide
    if score >= threshold:
        advice = f"Match found from image: {match_value}"
    elif match_value != "None":
        title_brand, title_score, title_ratio, image_score, hybrid_value = _select_hybrid_title_candidate(
            extracted_brand,
            title,
            filtered_choices,
        )
        current_title_tokens = set(normalize_text(title).split())
        current_match_tokens = normalize_text(match_value).split()
        if current_match_tokens:
            current_title_overlap = len(set(current_match_tokens) & current_title_tokens)
            current_title_ratio = current_title_overlap / len(current_match_tokens)
        else:
            current_title_ratio = 0.0
        current_hybrid_value = current_title_ratio + score / 100.0

        if (
            title_brand
            and title_score >= TITLE_MATCH_THRESHOLD
            and hybrid_value > current_hybrid_value
        ):
            advice = (
                f"Low image confidence ({float(score):.2f}%); "
                f"hybrid title+image match: {title_brand} ({title_score:.2f}%)"
            )
            match_value, score = title_brand, title_score
        else:
            advice = (
                f"Low confidence image match ({float(score):.2f}%); "
                f"keeping image-derived brand: {match_value}"
            )
    else:
        title_brand, title_score = match_from_title(title, normalized_index)
        if title_brand and title_score >= TITLE_MATCH_THRESHOLD:
            advice = (
                f"No image candidate found; title fallback matched: {title_brand} ({title_score:.2f}%)"
            )
            match_value, score = title_brand, title_score
        else:
            advice = f"No brand candidate found from image; title fallback failed."

    _print_summary(extracted_brand, match_value, score, advice, start_time)


def _print_summary(extracted, match_value, score, advice, start_time):
    duration = round(time.time() - start_time, 2)
    print(f"\n{'=' * 60}")
    print("RESULT")
    print(f"{'=' * 60}")
    print(f"Extracted : {extracted}")
    print(f"Match     : {match_value}")
    print(f"Score     : {float(score):.2f}%")
    print(f"Advice    : {advice}")
    print(f"Duration  : {duration} seconds")
    print(f"{'=' * 60}\n")


def _run_ai_title_fallback(title, choices, extracted, prefix, start_time, threshold=MATCH_THRESHOLD):
    ai_title_brand = extract_brand_from_title_with_ai(title)
    print(f"      AI extracted from title: {ai_title_brand!r}")

    if ai_title_brand and not ai_title_brand.startswith("Error:") and "no brand" not in ai_title_brand.lower():
        exact_match = _find_exact_match(ai_title_brand, choices)
        if exact_match is not None:
            advice = f"{prefix}; AI title extraction: {ai_title_brand} (exact match)"
            _print_summary(extracted, exact_match, 100.0, advice, start_time)
            return

        candidate_pool = _find_title_candidates_from_ai(ai_title_brand, choices)
        if candidate_pool:
            best_candidate, best_title_score = _select_best_title_candidate(
                title,
                candidate_pool,
            )
            if best_candidate is not None and best_title_score >= threshold:
                advice = f"{prefix}; AI title extraction + title match: {ai_title_brand} -> {best_candidate} ({best_title_score:.2f}%)"
                _print_summary(extracted, best_candidate, best_title_score, advice, start_time)
                return

        result = process.extractOne(
            ai_title_brand,
            choices,
            processor=normalize_text,
            scorer=fuzz.token_set_ratio,
        )
        if result is not None:
            match_value, score, _ = result
            if score >= threshold:
                advice = f"{prefix}; AI title extraction: {ai_title_brand} -> {match_value} ({score:.2f}%)"
            else:
                advice = f"{prefix}; AI title extraction found weak match: {ai_title_brand} -> {match_value} ({score:.2f}%)"
            _print_summary(extracted, match_value, score, advice, start_time)
            return

    advice = f"{prefix}; AI title extraction failed or no CSV match."
    _print_summary(extracted, "None", 0, advice, start_time)


def run_hybrid_regression():
    """Run the hybrid image/title matching regression case."""
    print("\nRunning hybrid regression case:")
    extracted_brand = "Sun Bum - Road Tripper"
    title = "Sun Bum Road Tripper Sunscreen Kit - 3ct"

    df = pd.read_csv(CSV_PATH, dtype=str, on_bad_lines='skip', encoding='latin-1')
    choices = df["brand_nm"].dropna().unique().tolist()
    normalized_index = [(normalize_text(c), c) for c in choices]

    clean_extracted = normalize_text(extracted_brand)
    tokens = clean_extracted.split()
    filtered_choices = []
    core_brand = ""
    if tokens:
        if len(tokens) >= 2:
            core_brand = " ".join(tokens[:2])
            filtered_choices = [orig for norm, orig in normalized_index if core_brand in norm]
        if not filtered_choices:
            core_brand = tokens[0]
            filtered_choices = [orig for norm, orig in normalized_index if core_brand in norm]

    if not filtered_choices:
        print("No filtered candidates found for regression case.")
        return

    result = process.extractOne(
        extracted_brand,
        filtered_choices,
        processor=normalize_text,
        scorer=fuzz.token_set_ratio,
    )
    match_value, score, _ = result
    print(f"Image candidate: {match_value} ({score:.2f}%)")

    title_brand, title_score, title_ratio, image_score, hybrid_value = _select_hybrid_title_candidate(
        extracted_brand,
        title,
        filtered_choices,
    )

    print(f"Hybrid candidate: {title_brand} ({title_score:.2f}%), title ratio={title_ratio:.2f}, hybrid_value={hybrid_value:.3f}")

    if title_brand == "Sun Bum Sunscreen":
        print("Regression PASSED: hybrid candidate is Sun Bum Sunscreen")
    else:
        print("Regression FAILED: hybrid candidate is not Sun Bum Sunscreen")


def run_title_fallback_regression():
    """Run the title fallback regression case for Boots & Barkley."""
    print("\nRunning title fallback regression case:")
    title = "Americana Cat Toy - Boots & Barkley™"
    ai_title_brand = "Boots & Barkley Cat Bed"

    df = pd.read_csv(CSV_PATH, dtype=str, on_bad_lines='skip', encoding='latin-1')
    choices = df["brand_nm"].dropna().unique().tolist()

    candidate_pool = _find_title_candidates_from_ai(ai_title_brand, choices)
    if not candidate_pool:
        print("No candidates found from AI title extraction.")
        return

    best_candidate, best_score = _select_best_title_candidate(title, candidate_pool)
    print(f"Best candidate: {best_candidate} ({best_score:.2f}%)")

    if best_candidate == "Boots & Barkley Cat Toys":
        print("Regression PASSED: selected Boots & Barkley Cat Toys")
    else:
        print("Regression FAILED: selected something else")


def main():
    parser = argparse.ArgumentParser(description="Test brand extraction + matching for a single image URL.")
    parser.add_argument("url", nargs="?", help="Image URL to test")
    parser.add_argument("--title", default="", help="Optional product title for fallback matching")
    parser.add_argument("--csv", default=CSV_PATH, help=f"Brand list CSV (default: {CSV_PATH})")
    parser.add_argument("--threshold", type=int, default=MATCH_THRESHOLD,
                        help=f"Match threshold (default: {MATCH_THRESHOLD})")
    parser.add_argument("--regression", action="store_true", help="Run the hybrid regression test case")
    args = parser.parse_args()

    if args.regression:
        run_hybrid_regression()
        run_title_fallback_regression()
        return

    url = args.url
    title = args.title

    if not url:
        url = input("Enter image URL: ").strip()
        if not url:
            print("No URL provided. Exiting.")
            return
        title = input("Enter title (optional, press Enter to skip): ").strip()

    test_single_url(url, title=title, csv_path=args.csv, threshold=args.threshold)


if __name__ == "__main__":
    main()
