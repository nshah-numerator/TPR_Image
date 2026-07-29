"""
brand_read_v2.py

Cleaned-up version of brand_read.py:
  - Fixes CSV header/row column mismatch in save_results
  - Fixes URL-error branch arg count
  - Short-circuits on OpenAI extraction errors
  - Reuses one SQL connection across the batch
  - Loads brand CSV once and precomputes normalized choices
  - Adds basic retry + HEAD->GET fallback for URL checks
  - Moves SQL config to environment variables (with safe defaults)
  - Wraps entrypoint in `if __name__ == "__main__":`

Original logic for brand extraction prompt, anchor filtering, and
fuzzy matching is preserved.
"""

import os
import csv
import re
import time
import unicodedata
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import pyodbc
import requests
from requests.exceptions import RequestException
from dotenv import load_dotenv
from openai import OpenAI
from rapidfuzz import process, utils, fuzz


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

# OpenAI
client = OpenAI()
MODEL_NAME = "gpt-4o"
OPENAI_TIMEOUT = 30  # seconds
EXTRACT_PROMPT = (
    "provide Brand name with product in short dont need any description. "
    "If you cannot provide a specific brand or cannot determine brand then "
    "just mention 'No Brand Mentioned in image'. "
    "When you find chocolate replace with candy. "
    "If image is blurred or not readable then just mention 'oh! can not read'."
    "if Brand contains H-E-B then consider as H.E.B."
    "if Brand contains HappyBABY then consider as Happy Baby."
)

TITLE_EXTRACT_PROMPT = (
    "Extract the brand name from this product title. "
    "Return ONLY the brand name, nothing else. "
    "Focus on the brand/manufacturer, not product type or features."
)

# Matching
MATCH_THRESHOLD = 80
TITLE_MATCH_THRESHOLD = 60  # threshold for title-based fallback match
LOG_FILE = "brand_matching_log_v2.csv"
CSV_PATH = "brand_list.csv"
DEBUG_MATCHING = os.getenv("DEBUG_BRAND_MATCH", "False").lower() in ("1", "true", "yes")

# Sentinels returned by the prompt when the model cannot read the brand or when
# no brand is present in the image.
# Keep lowercase for case-insensitive comparison.
UNREADABLE_SENTINEL = "oh! can not read"
NO_BRAND_SENTINEL = "no brand mentioned in image"

# SQL Server (Windows Authentication). Override via .env if desired.
SQL_SERVER = os.getenv("SQL_SERVER", "BATMAN")
SQL_DATABASE = os.getenv("SQL_DATABASE", "ADCEntry")
SQL_DRIVER = os.getenv("SQL_DRIVER", "ODBC Driver 17 for SQL Server")
CONN_STR = (
    f"Driver={{{SQL_DRIVER}}};"
    f"Server={SQL_SERVER};"
    f"Database={SQL_DATABASE};"
    "Trusted_Connection=yes;"
)


def create_sql_connection():
    """Open a fresh SQL Server connection."""
    return pyodbc.connect(CONN_STR)


# Retry settings
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _retry(func, *args, **kwargs):
    """Tiny retry helper: MAX_RETRIES additional attempts after the first."""
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - intentional broad catch for retry
            last_exc = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
    raise last_exc


def normalize_text(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("utf-8")
    # Preserve common acronyms like H.E.B or H-E-B so they don't tokenize into
    # individual letters and distort fuzzy overlap scoring.
    text = re.sub(r"\b(?:[A-Za-z][.-]){2,}[A-Za-z]\b", lambda m: re.sub(r"[.-]", "", m.group(0)), text)
    return utils.default_process(text)


def is_no_brand_response(text):
    if not text:
        return False
    return NO_BRAND_SENTINEL in normalize_text(text)


def _is_safe_http_url(url):
    """Allow only http/https with a hostname (basic SSRF guard)."""
    try:
        p = urlparse(url)
    except Exception:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc)


def check_url_accessibility(url, timeout=5):
    """HEAD first; if non-200 (some CDNs reject HEAD), fall back to a tiny GET."""
    if not _is_safe_http_url(url):
        return False
    try:
        resp = _retry(requests.head, url, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            return True
        # Fallback for CDNs that reject HEAD (405) or return odd codes
        resp = _retry(
            requests.get,
            url,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
            headers={"Range": "bytes=0-0"},
        )
        return resp.status_code in (200, 206)
    except RequestException:
        return False


# ---------------------------------------------------------------------------
# OpenAI extraction
# ---------------------------------------------------------------------------
def get_brand_from_image(image_url):
    """Extracts the brand name using GPT-4o vision. Returns 'Error: ...' on failure."""
    def _call():
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": EXTRACT_PROMPT},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=50,
            timeout=OPENAI_TIMEOUT,
        )

    try:
        response = _retry(_call)
        return response.choices[0].message.content.strip()
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


def extract_brand_from_title_with_ai(title):
    """Extract brand name from product title using GPT-4o. Returns 'Error: ...' on failure."""
    if not title:
        return "No Brand Found"
    
    def _call():
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": f"{TITLE_EXTRACT_PROMPT}\n\nTitle: {title}",
                }
            ],
            max_tokens=30,
            timeout=OPENAI_TIMEOUT,
        )
    
    try:
        response = _retry(_call)
        return response.choices[0].message.content.strip()
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Output sinks
# ---------------------------------------------------------------------------
def save_results(extracted, matched, score, advice, duration, file_path=LOG_FILE):
    """Append a row to the flat CSV log."""
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "Timestamp",
                    "Extracted_from_Image",
                    "Matched_from_CSV",
                    "Confidence_Score",
                    "Advice",
                    "Duration_Seconds",
                ]
            )
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow(
            [timestamp, extracted, matched, f"{float(score):.2f}%", advice, duration]
        )


def save_to_sql(cursor, extracted, matched, score, advice, image_url, sku, product_code, title):
    """Insert one matching result using a shared cursor.

    If the shared cursor loses its SQL connection, retry with a fresh
    short-lived connection to avoid batch timeout/disconnect issues.
    """
    insert_query = """
        INSERT INTO TPR_BrandMatchResult
            (ExtractedBrand, MatchBrand, MatchScore, MatchAdvice, iurl, sku, Product_Code, Title)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    if cursor is None:
        print("Skipping SQL write because no SQL cursor is available.")
        return

    try:
        cursor.execute(
            insert_query,
            (extracted, matched, float(score), advice, image_url, sku, product_code, title),
        )
        cursor.connection.commit()
    except pyodbc.Error as e:
        print(f"Failed to write to SQL with shared cursor: {e}")
        retry_conn = None
        retry_cursor = None
        try:
            retry_conn = create_sql_connection()
            retry_cursor = retry_conn.cursor()
            retry_cursor.execute(
                insert_query,
                (extracted, matched, float(score), advice, image_url, sku, product_code, title),
            )
            retry_conn.commit()
            print("Retry succeeded with a new SQL connection.")
        except pyodbc.Error as retry_err:
            print(f"SQL retry failed: {retry_err}")
        finally:
            if retry_cursor is not None:
                try:
                    retry_cursor.close()
                except Exception:
                    pass
            if retry_conn is not None:
                try:
                    retry_conn.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def match_from_title(title, normalized_index, threshold=TITLE_MATCH_THRESHOLD):
    """Try to identify a brand from the product title.

    Strategy:
      1. Direct substring match of the normalized brand inside the normalized
         title (longest brand first, to avoid short-prefix collisions).
         Returns score 100 on hit.
      2. Fuzzy `partial_ratio` against all brand names. Brand text typically
         appears as a substring of the title, so partial_ratio is the right
         scorer here. Anchor filtering is intentionally skipped because
         titles are long and noisy.

    Returns (brand, score) where brand is None if no match meets `threshold`.
    """
    if not title:
        return None, 0
    norm_title = normalize_text(title)
    if not norm_title:
        return None, 0

    # 1. Direct substring (highest confidence). Sort by length DESC so a
    #    longer brand name (e.g., "hershey kisses") wins over a shorter
    #    prefix (e.g., "hershey") when both appear.
    for norm, orig in sorted(normalized_index, key=lambda x: -len(x[0])):
        if norm and norm in norm_title:
            return orig, 100.0

    # 2. Fuzzy partial_ratio fallback against all originals.
    originals = [orig for _, orig in normalized_index]
    result = process.extractOne(
        title,
        originals,
        processor=normalize_text,
        scorer=fuzz.partial_ratio,
    )
    if result is None:
        return None, 0
    match_value, score, _ = result
    if score >= threshold:
        return match_value, float(score)
    return None, 0


def _find_exact_match(extracted_brand, filtered_choices):
    """Return a CSV candidate that normalizes exactly to the extracted brand."""
    if not extracted_brand or not filtered_choices:
        return None
    norm_extracted = normalize_text(extracted_brand)
    for candidate in filtered_choices:
        if normalize_text(candidate) == norm_extracted:
            return candidate
    return None


def _debug_print_top_matches(extracted_brand, scored_candidates, top_n=5):
    if not DEBUG_MATCHING:
        return
    print(f"DEBUG: extracted_brand={extracted_brand}")
    for rank, (candidate, prefix_count, coverage, overlap_count, token_set_score, partial_score, token_count, length) in enumerate(scored_candidates[:top_n], start=1):
        print(
            f"  {rank:02d}. {candidate!r} | prefix={prefix_count} | coverage={coverage:.2f} | "
            f"overlap={overlap_count} | token_set={token_set_score:.2f} | partial={partial_score:.2f} | "
            f"tokens={token_count} | len={length}"
        )


def _common_prefix_length(a_tokens, b_tokens):
    max_len = min(len(a_tokens), len(b_tokens))
    for idx in range(max_len):
        if a_tokens[idx] != b_tokens[idx]:
            return idx
    return max_len


def _select_best_filtered_match(extracted_brand, choices):
    """Choose the best brand candidate using token-set scoring plus a stronger tie-breaker."""
    if not extracted_brand or not choices:
        return "None", 0.0

    extracted_norm = normalize_text(extracted_brand)
    extracted_tokens = extracted_norm.split()
    extracted_token_set = set(extracted_tokens)
    scored_candidates = []
    best_candidate = None
    best_metrics = (-1, -1.0, -1, -1.0, -1.0, -1, -1)

    for candidate in choices:
        candidate_norm = normalize_text(candidate)
        candidate_tokens = candidate_norm.split()
        if not candidate_tokens:
            continue

        token_set_score = float(
            fuzz.token_set_ratio(
                extracted_brand,
                candidate,
                processor=normalize_text,
            )
        )
        partial_score = float(
            fuzz.partial_ratio(
                extracted_brand,
                candidate,
                processor=normalize_text,
            )
        )
        overlap_count = len(set(candidate_tokens) & extracted_token_set)
        coverage = overlap_count / len(candidate_tokens)
        prefix_count = _common_prefix_length(extracted_tokens, candidate_tokens)
        token_count = len(candidate_tokens)
        metrics = (
            prefix_count,
            coverage,
            overlap_count,
            token_set_score,
            partial_score,
            token_count,
            len(candidate_norm),
        )
        scored_candidates.append((candidate, prefix_count, coverage, overlap_count, token_set_score, partial_score, token_count, len(candidate_norm)))

        if metrics > best_metrics:
            best_metrics = metrics
            best_candidate = candidate

    scored_candidates.sort(key=lambda item: (item[1], item[2], item[3], item[4], item[5], item[6], item[7]), reverse=True)
    _debug_print_top_matches(extracted_brand, scored_candidates)

    if best_candidate is None:
        return "None", 0.0
    return best_candidate, best_metrics[3]


def _find_title_candidates_from_ai(ai_title_brand, choices):
    """Return CSV candidates related to the AI-extracted title brand."""
    if not ai_title_brand or not choices:
        return []

    norm_ai_title = normalize_text(ai_title_brand)
    if not norm_ai_title:
        return []

    ai_tokens = set(norm_ai_title.split())
    if not ai_tokens:
        return []

    candidates = []
    for candidate in choices:
        norm_candidate = normalize_text(candidate)
        candidate_tokens = set(norm_candidate.split())
        if not candidate_tokens:
            continue

        overlap = ai_tokens & candidate_tokens
        if not overlap:
            continue

        # Keep candidates that share most of the extracted brand tokens.
        if ai_tokens.issubset(candidate_tokens) or len(overlap) >= max(1, len(ai_tokens) - 1):
            candidates.append(candidate)

    return candidates


def _select_hybrid_title_candidate(extracted_brand, title, filtered_choices):
    """Find the best title-supported candidate among image-filtered brands."""
    if not title or not filtered_choices:
        return None, 0, 0, 0, 0

    title_tokens = set(normalize_text(title).split())
    best_candidate = None
    best_title_score = 0.0
    best_title_ratio = 0.0
    best_image_score = 0.0
    best_hybrid_value = 0.0
    best_metrics = (-1.0, -1.0, -1.0, -1.0, -1, 0)

    for candidate in filtered_choices:
        candidate_tokens = normalize_text(candidate).split()
        if not candidate_tokens:
            continue

        overlap = len(set(candidate_tokens) & title_tokens)
        if overlap == 0:
            continue

        title_ratio = overlap / len(candidate_tokens)
        image_score = float(
            fuzz.token_set_ratio(
                extracted_brand,
                candidate,
                processor=normalize_text,
            )
        )
        title_score = float(
            fuzz.partial_ratio(
                title,
                candidate,
                processor=normalize_text,
            )
        )
        hybrid_value = title_ratio + (image_score + title_score) / 200.0
        metrics = (
            title_ratio,
            overlap,
            title_score,
            image_score,
            hybrid_value,
            -len(candidate_tokens),
        )

        if metrics > best_metrics:
            best_candidate = candidate
            best_title_score = title_score
            best_title_ratio = title_ratio
            best_image_score = image_score
            best_hybrid_value = hybrid_value
            best_metrics = metrics

    if best_candidate is None:
        return None, 0, 0, 0, 0

    return best_candidate, best_title_score, best_title_ratio, best_image_score, best_hybrid_value


def _select_best_title_candidate(title, candidates):
    """Choose the best CSV candidate using title token overlap + title score."""
    if not title or not candidates:
        return None, 0.0

    title_tokens = set(normalize_text(title).split())
    best_candidate = None
    best_score = -1.0
    best_title_score = 0.0

    for candidate in candidates:
        candidate_tokens = set(normalize_text(candidate).split())
        if not candidate_tokens:
            continue

        overlap = len(candidate_tokens & title_tokens)
        if overlap == 0:
            continue

        title_score = fuzz.token_set_ratio(
            title,
            candidate,
            processor=normalize_text,
        )
        combined_score = overlap * 100.0 + float(title_score)

        if combined_score > best_score:
            best_candidate = candidate
            best_score = combined_score
            best_title_score = float(title_score)

    return best_candidate, best_title_score


def _title_fallback_with_ai(title, choices, normalized_index, cursor, extracted, advice_prefix, image_url, sku, product_code, start_time, threshold=TITLE_MATCH_THRESHOLD):
    """Try title fallback using AI-assisted title extraction, exact candidate ranking, and fuzzy fallback."""
    if not title:
        advice = f"{advice_prefix}; no title available for fallback."
        _persist_result(cursor, extracted, "None", 0, advice,
                        image_url, sku, product_code, title, start_time)
        return

    ai_title_brand = extract_brand_from_title_with_ai(title)
    if ai_title_brand and not ai_title_brand.startswith("Error:") and "no brand" not in ai_title_brand.lower():
        exact_match = _find_exact_match(ai_title_brand, choices)
        if exact_match is not None:
            advice = f"{advice_prefix}; AI title extraction: {ai_title_brand} (exact match)"
            _persist_result(cursor, extracted, exact_match, 100.0, advice,
                            image_url, sku, product_code, title, start_time)
            return

        candidate_pool = _find_title_candidates_from_ai(ai_title_brand, choices)
        if candidate_pool:
            best_candidate, best_title_score = _select_best_title_candidate(
                title,
                candidate_pool,
            )
            if best_candidate is not None and best_title_score >= threshold:
                advice = f"{advice_prefix}; AI title extraction + title match: {ai_title_brand} -> {best_candidate} ({best_title_score:.2f}%)"
                _persist_result(cursor, extracted, best_candidate, best_title_score, advice,
                                image_url, sku, product_code, title, start_time)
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
                advice = f"{advice_prefix}; AI title extraction: {ai_title_brand} -> {match_value} ({score:.2f}%)"
            else:
                advice = f"{advice_prefix}; AI title extraction found weak match: {ai_title_brand} -> {match_value} ({score:.2f}%)"
            _persist_result(cursor, extracted, match_value, score, advice,
                            image_url, sku, product_code, title, start_time)
            return
        advice = f"{advice_prefix}; AI title extraction: {ai_title_brand} (no CSV match)"
        _persist_result(cursor, extracted, "None", 0, advice,
                        image_url, sku, product_code, title, start_time)
        return

    advice = f"{advice_prefix}; title fallback failed."
    _persist_result(cursor, extracted, "None", 0, advice,
                    image_url, sku, product_code, title, start_time)


def _persist_result(cursor, extracted, match_value, score, advice, image_url, sku, product_code, title, start_time):
    """Write to CSV log + SQL and print a summary block."""
    duration = round(time.time() - start_time, 2)
    save_results(extracted, match_value, score, advice, duration)
    if cursor is not None:
        save_to_sql(cursor, extracted, match_value, score, advice, image_url, sku, product_code, title)
    print(f"\n{'=' * 40}")
    print(f"Extracted: {extracted}")
    print(f"Match:     {match_value}")
    print(f"Score:     {float(score):.2f}%")
    print(f"Advice:    {advice}")
    print(f"Time Taken: {duration} seconds")
    print(f"{'=' * 40}\n")


def match_and_advise(image_url, sku, product_code, title, choices, normalized_index, cursor, threshold=MATCH_THRESHOLD):
    """
    choices:           list[str] of original brand names
    normalized_index:  list[tuple[str, str]] -> (normalized, original) precomputed
    cursor:            shared pyodbc cursor (or None to skip SQL)

    Image is always the primary source. When the image path fails (URL error,
    extraction error, unreadable text, or low fuzzy score), the product
    `title` is used as a fallback signal.
    """
    start_time = time.time()

    # 1. URL check. If the image is not accessible, fall back to the same
    #    title matching flow used when the model reports no brand in the image.
    if not check_url_accessibility(image_url):
        extracted = "Error: Image URL not accessible or broken"
        _title_fallback_with_ai(
            title,
            choices,
            normalized_index,
            cursor,
            extracted,
            "URL_ERROR",
            image_url,
            sku,
            product_code,
            start_time,
            threshold=TITLE_MATCH_THRESHOLD,
        )
        return

    # 2. Extract brand from image
    extracted_brand = get_brand_from_image(image_url)

    # 3. OpenAI / network error -> use the same title fallback workflow as
    #    URL access failures, because the image did not produce valid brand text.
    if extracted_brand.startswith("Error:"):
        _title_fallback_with_ai(
            title,
            choices,
            normalized_index,
            cursor,
            extracted_brand,
            "EXTRACTION_ERROR",
            image_url,
            sku,
            product_code,
            start_time,
            threshold=TITLE_MATCH_THRESHOLD,
        )
        return

    # 3a. Model explicitly says no brand is mentioned in the image -> use the
    #    same title fallback workflow as the URL-error branch.
    if is_no_brand_response(extracted_brand):
        _title_fallback_with_ai(
            title,
            choices,
            normalized_index,
            cursor,
            extracted_brand,
            "No brand in image",
            image_url,
            sku,
            product_code,
            start_time,
            threshold=TITLE_MATCH_THRESHOLD,
        )
        return

    # 3b. Model returned the unreadable sentinel -> title fallback.
    stripped = extracted_brand.strip()
    if (not stripped) or stripped.lower() == UNREADABLE_SENTINEL:
        _title_fallback_with_ai(
            title,
            choices,
            normalized_index,
            cursor,
            extracted_brand or UNREADABLE_SENTINEL,
            "IMAGE_UNREADABLE",
            image_url,
            sku,
            product_code,
            start_time,
            threshold=TITLE_MATCH_THRESHOLD,
        )
        return

    # 4. Anchor filtering (2-word, then 1-word fallback) on image text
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

    # 5. Fuzzy match within filtered set
    if not filtered_choices:
        match_value, score = "None", 0
    else:
        exact_match = _find_exact_match(extracted_brand, filtered_choices)
        if exact_match is not None:
            match_value, score = exact_match, 100.0
        else:
            match_value, score = _select_best_filtered_match(
                extracted_brand,
                filtered_choices,
            )

    # 6. Decide: use title only when it improves a low-confidence image match.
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

        extracted_tokens = clean_extracted.split()
        current_match_prefix = _common_prefix_length(extracted_tokens, current_match_tokens)
        title_candidate_prefix = _common_prefix_length(extracted_tokens, normalize_text(title_brand).split()) if title_brand else 0

        if (
            title_brand
            and title_score >= TITLE_MATCH_THRESHOLD
            and hybrid_value > current_hybrid_value
            and title_candidate_prefix >= current_match_prefix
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

    _persist_result(cursor, extracted_brand, match_value, score, advice,
                    image_url, sku, product_code, title, start_time)


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------
def process_all_urls(csv_path=CSV_PATH):
    # Load brand list once and precompute normalized form
    df = pd.read_csv(csv_path, dtype=str, on_bad_lines='skip',encoding='latin-1')
    choices = df["brand_nm"].dropna().unique().tolist()
    normalized_index = [(normalize_text(c), c) for c in choices]

    # Open SQL connection once for the whole batch
    conn = None
    cursor = None
    try:
        conn = pyodbc.connect(CONN_STR)
        cursor = conn.cursor()
    except pyodbc.Error as e:
        print(f"SQL Server connection failed (continuing without SQL writes): {e}")

    # Pull URLs
    try:
        if cursor is None:
            print("No SQL cursor available; cannot fetch URLs from table.")
            return

        cursor.execute("SELECT image_url,sku,product_code,title FROM TPR_BrandMatch")
        rows = cursor.fetchall()

        for row in rows:
            current_url = row[0]
            current_sku = row[1]
            current_product_code = row[2]
            if not current_url:
                continue
            current_title = row[3]
            print(f"\nProcessing URL: {current_url} (SKU: {current_sku}, Product Code: {current_product_code}, Title: {current_title})")
            match_and_advise(current_url, current_sku, current_product_code, current_title, choices, normalized_index, cursor)
    except pyodbc.Error as e:
        print(f"SQL Server Error while reading URLs: {e}")
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    process_all_urls(CSV_PATH)
