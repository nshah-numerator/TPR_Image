import os
from dotenv import load_dotenv, find_dotenv
import pandas as pd
from openai import OpenAI
import csv
import requests # Added for pre-checking
from requests.exceptions import RequestException
from rapidfuzz import process, utils, fuzz # Added fuzz
import unicodedata
import pyodbc
import time  # New import for timing
from datetime import datetime


load_dotenv()
# 1. Setup 
# The client automatically looks for the 'OPENAI_API_KEY' environment variable
client = OpenAI()
#    api_key = os.environ.get("OPENAI_API_KEY"),
#)

# 1. Connection String for Windows Authentication
# Note: 'Trusted_Connection=yes' uses your current Windows login
conn_str = (
    r'Driver={SQL Server};'
    r'Server=BATMAN;'
    r'Database=ADCEntry;'
    r'Trusted_Connection=yes;'
)

def get_brand_from_image(image_url):
    """Extracts the brand name using GPT-4o vision."""
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "provide Brand name with product in short dont need any description"
                        "if you can not provide specific brand or can not determine brand then just mention 'Oh! can not read'"
                        "when you find chocolate replace with candy"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=50
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"

def save_results(extracted, matched, score, advice, duration, file_path="brand_matching_log.csv"):
    """Saves the results to a flat CSV file."""
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header only if the file is being created for the first time
        if not file_exists:
            writer.writerow(['Extracted_from_Image', 'Matched_from_CSV', 'Confidence_Score', 'Advice'])
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([extracted, matched, f"{score:.2f}%", advice, duration])



def normalize_text(text):
    if not text: return ""
    # Remove accents (Rosé -> Rose)
    text = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode('utf-8')
    # Standardize (lowercase, strip whitespace)
    return utils.default_process(text)

def check_url_accessibility(url, timeout=5):
    """Checks if the URL is valid and accessible."""
    try:
        # Use a HEAD request to quickly check status without downloading the whole image
        response = requests.head(url, timeout=timeout, allow_redirects=True)
        # 200 means OK, 4xx/5xx are errors
        return response.status_code == 200
    except RequestException:
        return False

def match_and_advise(image_url, csv_path, threshold=90):
    start_time = time.time()  # Start the clock
     # 1. NEW: Check if the URL works first
    if not check_url_accessibility(image_url):
        error_msg = "Error: Image URL not accessible or broken"
        # Log the error to your flat file
        save_results(error_msg, "None", 0, "URL_ERROR")
        print(f"\n!!! {error_msg} !!!")
        return # Stop execution for this URL
    
    df = pd.read_csv(csv_path, dtype=str)
    choices = df['brand_nm'].dropna().unique().tolist()
    extracted_brand = get_brand_from_image(image_url)
    
    clean_extracted = normalize_text(extracted_brand)
    tokens = clean_extracted.split()
    
    filtered_choices = []
    core_brand = ""

    if tokens:
        # TIER 1: Try 2-word anchor (Best for GoGo SqueeZ, Arm & Hammer)
        if len(tokens) >= 2:
            core_brand = " ".join(tokens[:2])
            filtered_choices = [c for c in choices if core_brand in normalize_text(c)]
        
        # TIER 2: Fallback to 1-word anchor (Best for Enzymedica, Salvare)
        # Only runs if TIER 1 found nothing
        if not filtered_choices:
            core_brand = tokens[0]
            filtered_choices = [c for c in choices if core_brand in normalize_text(c)]

    # Matching Logic
    if not filtered_choices:
        match_value, score = "None", 0
        advice = f"No brand match found for tokens in '{extracted_brand}'"
    else:
        # Match only within the filtered brand list
        result = process.extractOne(
            extracted_brand, 
            filtered_choices, 
            processor=normalize_text, 
            scorer=fuzz.token_set_ratio
        )
        match_value, score, _ = result
        
        if score >= threshold:
            advice = f"Match found: {match_value}"
        else:
            advice = f"Low confidence match. Use Image text: {extracted_brand}"

    # Calculate duration
    end_time = time.time()
    duration = round(end_time - start_time, 2) # e.g., 3.45 seconds

    # Save and Display
    save_results(extracted_brand, match_value, score, advice,duration)

    # Save to SQL Server
    save_to_sql(extracted_brand, match_value, score, advice)

    print(f"\n{'='*40}")
    print(f"Extracted: {extracted_brand}")
    print(f"Match:     {match_value}")
    print(f"Score:     {score:.2f}%")
    print(f"Advice:    {advice}")
    print(f"Time Taken: {duration} seconds")
    print(f"{'='*40}\n")

# --- Test Area ---

#iurl = "https://dsom-imager-prod.shipt.com/5a3dee04-68b7-11ef-976a-b39ffc28c6c8/06160ee7-fd43-4863-a67f-9cf8570a7633.jpeg"  # Replace with your URL
#cpath = "brandsize_new.csv"  # Replace with your local CSV path

#match_and_advise(iurl, cpath)

def save_to_sql(extracted, matched, score, advice):
    """Inserts matching results into a SQL Server table."""
    try:
        # Establish connection using Windows Authentication
        conn = pyodbc.connect(conn_str)
        cursor = conn.cursor()
        
        # SQL Insert Statement with placeholders (?) for security
        insert_query = """
            INSERT INTO dummy_BrandMatchResults 
            ( ExtractedBrand, MatchBrand, MatchScore, MatchAdvice)
            VALUES (?, ?, ?, ?)
        """
        
        # Execute the insert
        cursor.execute(insert_query, (
            extracted, 
            matched, 
            float(score), 
            advice
        ))
        
        # Commit the transaction to save changes
        conn.commit()
        
        cursor.close()
        conn.close()
    except pyodbc.Error as e:
        print(f"Failed to write to SQL: {e}")

def process_all_urls(csv_path):
    try:
        # Establish Connection
        conn = pyodbc.connect(conn_str)
        cursor = conn.cursor()
        
        # 2. Fetch URLs from your SQL Table
        # Replace 'ImageUrlColumn' and 'YourTableName' with your actual names
        query = "SELECT iurl FROM dummy_brand"
        cursor.execute(query)
        
        # 3. Loop through each row in the result set
        for row in cursor.fetchall():
            current_url = row[0]
            if current_url:
                print(f"\nProcessing URL: {current_url}")
                # Call your existing matching function
                match_and_advise(current_url, csv_path)
                
        # Close connection when done
        cursor.close()
        conn.close()
        
    except pyodbc.Error as e:
        print(f"SQL Server Error: {e}")

# --- To Run ---
process_all_urls("brandsize_new.csv")
