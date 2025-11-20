"""
3-Stage Invoice Processing for F1 Score Analysis

This script processes invoices through 3 stages and generates 3 separate Excel files:
1. Stage 1: Raw extraction (no preprocessing) - Basic Prompt
2. Stage 2: Enhanced images (with preprocessing) - Basic Prompt
3. Stage 3: Full pipeline (with business rules) - Enhanced Prompt

Usage:
    python main_3stage.py --input ./invoices/ --output ./results/
"""

import os
import re
import json
import base64
import pandas as pd
import time
import shutil
import argparse
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from image_processor2 import process_images_in_folder
from ibm_watsonx_ai import APIClient
from concurrent.futures import ThreadPoolExecutor, as_completed


###### CONFIGURATION ######
API_KEY = "1tUaBBOsINPb_nJpsjFHk3BWVqK31EiJx0mGZ3MdcTD2"
SERVICE_URL = "https://us-south.ml.cloud.ibm.com"
PROJECT_ID = "941c4b12-e9b4-4518-94d7-4f4cdf4aa398"
MODEL_ID = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"

###### STATE CODES ######
STATE_CODES = {
    '01': 'Jammu & Kashmir', '02': 'Himachal Pradesh', '03': 'Punjab', '04': 'Chandigarh',
    '05': 'Uttarakhand', '06': 'Haryana', '07': 'Delhi', '08': 'Rajasthan', '09': 'Uttar Pradesh',
    '10': 'Bihar', '11': 'Sikkim', '12': 'Arunachal Pradesh', '13': 'Nagaland', '14': 'Manipur',
    '15': 'Mizoram', '16': 'Tripura', '17': 'Meghalaya', '18': 'Assam', '19': 'West Bengal',
    '20': 'Jharkhand', '21': 'Odisha', '22': 'Chhattisgarh', '23': 'Madhya Pradesh', '24': 'Gujarat',
    '25': 'Daman & Diu', '26': 'Dadra & Nagar Haveli', '27': 'Maharashtra', '28': 'Andhra Pradesh',
    '29': 'Karnataka', '30': 'Goa', '31': 'Lakshadweep', '32': 'Kerala', '33': 'Tamil Nadu',
    '34': 'Puducherry', '35': 'Telangana', '36': 'Andaman & Nicobar Islands', '37': 'Others'
}

###### SETUP CONNECTION ######
creds = Credentials(url=SERVICE_URL, api_key=API_KEY)
api_client = APIClient(creds)
api_client.set.default_project(PROJECT_ID)
model = ModelInference(api_client=api_client, model_id=MODEL_ID)

info = model.get_details()
print(f"✅ Connected to model: {info['model_id']}")
generation_params = {"max_tokens": 2048, "temperature": 0.2}


###### BASIC PROMPT (Stage 1 & 2) ######
basic_prompt = """
You are a professional OCR-based invoice data extractor.

Read the following invoice image carefully and extract every visible line item and key details in clean JSON.

### Rules
- Extract all rows from the items table (do not skip any).
- Include SGST, CGST, and IGST if visible.
- Also extract the overall Net Total or Grand Total of the invoice.
- Return only valid JSON, no markdown or explanations.
- If any value is missing, leave it blank ("").

### Required JSON structure
{
  "invoiceNumber": "",
  "invoiceDate": "",
  "supplierName": "",
  "gstNumber": "",
  "netTotal": "",
  "items": [
    {
      "itemNo": "",
      "description": "",
      "quantity": "",
      "rate": "",
      "sgst": "",
      "cgst": "",
      "igst": "",
      "tax": "",
      "itemAmount": ""
    }
  ]
}
"""


###### ENHANCED PROMPT (Stage 3 only) ######
enhanced_prompt = """
You are a professional OCR-based invoice data extractor.

Read the following invoice image carefully and extract every visible line item and key details in clean JSON.

########################
### GST NUMBER RULES ###
########################

You must detect the GST Number (GSTIN) using these rules:

1. A valid GSTIN is exactly 15 characters.
2. Format: AAABCDE1234F1Z5
   - Characters 1-2: State Code (numbers only)
   - Characters 3-7: Alphabets (A to Z)
   - Characters 8-11: Digits (0 to 9)
   - Character 12: Alphabet
   - Character 13: Digit (1 to 9 usually)
   - Character 14: Alphabet
   - Character 15: Alphanumeric (check digit)

3. Regex pattern (must match exactly):
   [0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z][A-Z][0-9A-Z]

4. Allowed state codes:
01=JK, 02=HP, 03=PB, 04=CH, 05=UK, 06=HR, 07=DL, 08=RJ, 09=UP,
10=BR, 11=SK, 12=AR, 13=NL, 14=MN, 15=MZ, 16=TR, 17=ML, 18=AS,
19=WB, 20=JH, 21=OR, 22=CT, 23=MP, 24=GJ, 25=DD, 26=DN, 27=MH,
28=AP (old), 29=KA, 30=GA, 31=LD, 32=KL, 33=TN, 34=PY, 35=AN,
36=TS, 37=AP (new)

Return the GSTIN ONLY if all rules match. Otherwise return "".

##################
### TAX RULES ###
##################

For SGST, CGST, and IGST:

- Always extract **percentage tax rate**, NOT the tax amount.
- Valid examples: 3, 5, 12, 18, 28, 9
- Invalid examples: 2578, 430.55, 128.80
- If the invoice shows tax as an amount, infer the percentage from nearby text (e.g., "SGST @ 9%" or "GST 18%").
- If unsure, return "".
- If SGST and CGST are both mentioned, record them as they appear.
- If IGST is mentioned, record it and set SGST="" and CGST="".
- If only a single combined tax term like "GST", "GST @ 18%", "Total GST 12%", or "Tax 28%" is mentioned (without specifying SGST/CGST/IGST), then:
   - Automatically split equally:
       sgst = (GST rate ÷ 2)
       cgst = (GST rate ÷ 2)
       igst = ""
   Example: GST 18% → sgst="9", cgst="9", igst=""
- If only tax amounts are visible, infer the percentage from nearby labels such as "@18%" or "9%".
- If unable to determine, return "".
- Do NOT extract itemAmount from the invoice. Always leave itemAmount blank ("") because it will be calculated programmatically. Even if the invoice shows the final amount, ignore it.
- Never guess, assume, or calculate itemAmount. Only return "" for itemAmount.

NO-VALUE RULE:
- remember If no tax value is visible near the item or tax summary, sytrictly set:
    sgst = ""
    cgst = ""
    igst = ""

########################
### RATE EXTRACTION RULES
########################
 
- The "rate" value must be extracted ONLY from the items table section of the invoice.
- The model must locate and read the row where item attributes (itemNo, description, quantity, rate, etc.) are presented.
- The rate should be extracted from the column labeled with keywords such as:
      "Rate", "Unit Rate", "Unit Price", "Unit Cost", "Price", "Basic Rate"
 
- The model must prioritize values printed under or next to these column headers, typically found in the middle section of the invoice where items are listed.
 
- The rate must NOT be taken from:
      - Summary area (totals, tax, round-off)
      - Top section (invoice header)
      - Bottom section (terms, declaration, banking info)
      - Any tax-related text blocks
 
- The rate must NOT be mistaken with:
      - Quantity
      - Amount
      - GST% or tax values
      - HSN/SAC code
      - Discount percentage or amount
 
- If the extracted numerical value appears with tax symbols (% or @), do NOT treat it as rate.
- If the rate is not clearly identifiable, return "".


##################
### OTHER RULES ###
##################

- Extract all rows from the items table – do not skip any.
- Include all visible taxes.
- Extract Net Total / Grand Total if visible.
- Return only valid JSON. No markdown. No explanations.
- Missing values must be "".

###############################
### REQUIRED JSON STRUCTURE ###
###############################

{
  "invoiceNumber": "",
  "invoiceDate": "",
  "supplierName": "",
  "gstNumber": "",
  "netTotal": "",
  "items": [
    {
      "itemNo": "",
      "description": "",
      "quantity": "",
      "rate": "",
      "sgst": "",
      "cgst": "",
      "igst": "",
      "tax": "",
      "itemAmount": ""
    }
  ]
}
"""


###### HELPER FUNCTIONS ######
def parse_amount(value):
    """Safely convert a numeric-like string to float."""
    try:
        return float(re.sub(r"[^\d.]+", "", str(value))) if value else 0.0
    except:
        return 0.0


def to_percent(val):
    """Convert tax value to percentage, ensuring it's in valid range 0-30"""
    try:
        num = float(re.sub(r"[^\d.]+", "", str(val))) if val else 0.0
        return num if 0 <= num <= 30 else 0.0
    except:
        return 0.0


def validate_gstin(gstin):
    """Validate GSTIN format"""
    gstin = str(gstin).strip().upper()
    if len(gstin) != 15:
        return False
    state_code = gstin[:2]
    pan = gstin[2:12]
    thirteenth = gstin[12]
    fourteenth = gstin[13]
    fifteenth = gstin[14]

    if state_code not in STATE_CODES:
        return False
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan):
        return False
    if not thirteenth.isdigit():
        return False
    if fourteenth != 'Z':
        return False
    if not re.match(r'^[A-Z0-9]$', fifteenth):
        return False
    return True


def get_next_session_number(base_dir: str) -> int:
    """Get next sequential session number"""
    existing_files = [f for f in os.listdir(base_dir) if f.startswith("stage1_raw_extraction_") and f.endswith(".xlsx")]
    
    if not existing_files:
        return 1
    
    numbers = []
    for f in existing_files:
        match = re.search(r'stage1_raw_extraction_(\d+)\.xlsx', f)
        if match:
            numbers.append(int(match.group(1)))
    
    return max(numbers) + 1 if numbers else 1


###### EXTRACTION FUNCTION ######
def extract_invoice(image_path: str, prompt: str, retries=1) -> dict:
    """Extracts data from a single invoice image using Watsonx.ai."""
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    data_url = f"data:{mime};base64,{img_b64}"

    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": prompt.strip()}
        ]
    }]

    for attempt in range(retries + 1):
        try:
            response = model.chat(messages=messages, params=generation_params)
            raw = response["choices"][0]["message"]["content"].strip()
            break
        except Exception as e:
            if attempt < retries:
                print(f"⚠️ Retry {attempt+1} for {os.path.basename(image_path)} due to {e}")
                time.sleep(3)
            else:
                raise

    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    data = {}
    if start != -1 and end > start:
        block = cleaned[start:end+1]
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            alt = block.replace("'", '"').replace("\n", " ").rstrip().rstrip(',')
            try:
                data = json.loads(alt)
            except Exception:
                print(f"⚠️ Failed to parse JSON for {os.path.basename(image_path)}")
    else:
        print(f"⚠️ No JSON detected in response for {os.path.basename(image_path)}")

    if not isinstance(data.get("items", []), list):
        data["items"] = []

    data["Image_File"] = os.path.basename(image_path)
    return data


###### STAGE 1: RAW EXTRACTION ######
def process_stage1_raw(raw_images_dir: str, output_dir: str, session_num: int) -> tuple:
    """
    Stage 1: Extract from raw images (no preprocessing) - Basic Prompt
    """
    print("\n" + "="*60)
    print("🔵 STAGE 1: RAW EXTRACTION (No Preprocessing - Basic Prompt)")
    print("="*60)
    
    files = [
        os.path.join(raw_images_dir, f)
        for f in os.listdir(raw_images_dir)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    ]
    
    if not files:
        print("⚠️ No image files found.")
        return None, None
    
    print(f"📁 Found {len(files)} images")
    print("🤖 Extracting with basic prompt (no preprocessing)...")
    
    results = []
    max_workers = min(6, len(files))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(extract_invoice, path, basic_prompt, retries=1): path for path in files}
        for n, future in enumerate(as_completed(future_to_path), start=1):
            path = future_to_path[future]
            try:
                data = future.result()
                print(f"[✓{n}/{len(files)}] {os.path.basename(path)} - {len(data.get('items', []))} items")
                results.append(data)
            except Exception as e:
                print(f"[✗] Error: {os.path.basename(path)} - {e}")
    
    # Create DataFrame (no business rules)
    expanded_rows = []
    for record in results:
        items = record.get("items", [])
        for item in items:
            expanded_rows.append({
                "Image_File": record.get("Image_File", ""),
                "invoiceNumber": record.get("invoiceNumber", ""),
                "invoiceDate": record.get("invoiceDate", ""),
                "supplierName": record.get("supplierName", ""),
                "gstNumber": record.get("gstNumber", ""),
                **item
            })
    
    df = pd.DataFrame(expanded_rows) if expanded_rows else None
    
    if df is not None:
        excel_path = os.path.join(output_dir, f"stage1_raw_extraction_{session_num:03d}.xlsx")
        df.to_excel(excel_path, index=False, sheet_name="Stage1_Raw", engine='openpyxl')
        print(f"✅ Stage 1 saved: {excel_path} ({len(df)} rows)")
    else:
        excel_path = None
        print("⚠️ No data extracted in Stage 1")
    
    return df, excel_path


###### STAGE 2: ENHANCED IMAGES (BASIC PROMPT) ######
def process_stage2_enhanced(raw_images_dir: str, output_dir: str, session_num: int) -> tuple:
    """
    Stage 2: Extract from enhanced images (with preprocessing) - Basic Prompt
    """
    print("\n" + "="*60)
    print("🟢 STAGE 2: ENHANCED IMAGES (With Preprocessing - Basic Prompt)")
    print("="*60)
    
    # Preprocess images
    preprocessed_dir = os.path.join(output_dir, f"preprocessed_session_{session_num}")
    os.makedirs(preprocessed_dir, exist_ok=True)
    
    print("🔧 Enhancing images (upscale, denoise, binarize)...")
    process_images_in_folder(raw_images_dir, preprocessed_dir, scale_factor=1.5)
    print("✅ Image enhancement completed")
    
    files = [
        os.path.join(preprocessed_dir, f)
        for f in os.listdir(preprocessed_dir)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    ]
    
    print(f"🤖 Extracting with basic prompt...")
    
    results = []
    max_workers = min(6, len(files))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(extract_invoice, path, basic_prompt, retries=1): path for path in files}
        for n, future in enumerate(as_completed(future_to_path), start=1):
            path = future_to_path[future]
            try:
                data = future.result()
                print(f"[✓{n}/{len(files)}] {os.path.basename(path)} - {len(data.get('items', []))} items")
                results.append(data)
            except Exception as e:
                print(f"[✗] Error: {os.path.basename(path)} - {e}")
    
    # Create DataFrame (no business rules yet)
    expanded_rows = []
    for record in results:
        items = record.get("items", [])
        for item in items:
            # Clean description only
            desc = str(item.get("description", ""))
            desc = re.sub(r"\bTVS\b", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?\s*\d{5,20}", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"\s{2,}", " ", desc).strip()
            item["description"] = desc
            
            expanded_rows.append({
                "Image_File": record.get("Image_File", ""),
                "invoiceNumber": record.get("invoiceNumber", ""),
                "invoiceDate": record.get("invoiceDate", ""),
                "supplierName": record.get("supplierName", ""),
                "gstNumber": record.get("gstNumber", ""),
                **item
            })
    
    df = pd.DataFrame(expanded_rows) if expanded_rows else None
    
    if df is not None:
        excel_path = os.path.join(output_dir, f"stage2_enhanced_images_{session_num:03d}.xlsx")
        df.to_excel(excel_path, index=False, sheet_name="Stage2_Enhanced", engine='openpyxl')
        print(f"✅ Stage 2 saved: {excel_path} ({len(df)} rows)")
    else:
        excel_path = None
        print("⚠️ No data extracted in Stage 2")
    
    # Cleanup preprocessed folder
    try:
        time.sleep(0.5)
        shutil.rmtree(preprocessed_dir)
        print("🧹 Cleaned up preprocessed files")
    except:
        pass
    
    return df, excel_path


###### STAGE 3: FULL PIPELINE WITH RULES (ENHANCED PROMPT) ######
def process_stage3_final(raw_images_dir: str, output_dir: str, session_num: int) -> tuple:
    """
    Stage 3: Full pipeline with business rules - Enhanced Prompt
    """
    print("\n" + "="*60)
    print("🟣 STAGE 3: FULL PIPELINE (With Business Rules - Enhanced Prompt)")
    print("="*60)
    
    # Preprocess images
    preprocessed_dir = os.path.join(output_dir, f"preprocessed_final_{session_num}")
    os.makedirs(preprocessed_dir, exist_ok=True)
    
    print("🔧 Enhancing images...")
    process_images_in_folder(raw_images_dir, preprocessed_dir, scale_factor=1.5)
    
    files = [
        os.path.join(preprocessed_dir, f)
        for f in os.listdir(preprocessed_dir)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    ]
    
    print(f"🤖 Extracting with enhanced prompt + business rules...")
    
    results = []
    max_workers = min(6, len(files))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(extract_invoice, path, enhanced_prompt, retries=1): path for path in files}
        for n, future in enumerate(as_completed(future_to_path), start=1):
            path = future_to_path[future]
            try:
                data = future.result()
                
                # Apply GSTIN validation
                gst_number = data.get("gstNumber", "")
                if not validate_gstin(gst_number):
                    print(f"   ⚠️ Invalid GSTIN: {gst_number}")
                    data["gstNumber"] = ""
                
                print(f"[✓{n}/{len(files)}] {os.path.basename(path)} - {len(data.get('items', []))} items")
                results.append(data)
            except Exception as e:
                print(f"[✗] Error: {os.path.basename(path)} - {e}")
    
    # Create DataFrame with full business rules
    expanded_rows = []
    for record in results:
        items = record.get("items", [])
        for item in items:
            # Clean description
            desc = str(item.get("description", ""))
            desc = re.sub(r"\bTVS\b", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?\s*\d{5,20}", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"\s{2,}", " ", desc).strip()
            item["description"] = desc
            
            # Apply tax validation and calculation
            sgst_p = to_percent(item.get("sgst", ""))
            cgst_p = to_percent(item.get("cgst", ""))
            igst_p = to_percent(item.get("igst", ""))
            
            combined_tax = sgst_p + cgst_p if sgst_p or cgst_p else igst_p
            item["tax"] = combined_tax
            
            # Programmatic item amount calculation
            rate = parse_amount(item.get("rate"))
            if rate > 0 and combined_tax > 0:
                final_amount = rate + (rate * combined_tax / 100)
            else:
                final_amount = rate
            
            item["itemAmount"] = round(final_amount, 2)
            
            expanded_rows.append({
                "Image_File": record.get("Image_File", ""),
                "invoiceNumber": record.get("invoiceNumber", ""),
                "invoiceDate": record.get("invoiceDate", ""),
                "supplierName": record.get("supplierName", ""),
                "gstNumber": record.get("gstNumber", ""),
                **item
            })
    
    df = pd.DataFrame(expanded_rows) if expanded_rows else None
    
    if df is not None:
        excel_path = os.path.join(output_dir, f"stage3_final_with_rules_{session_num:03d}.xlsx")
        df.to_excel(excel_path, index=False, sheet_name="Stage3_Final", engine='openpyxl')
        print(f"✅ Stage 3 saved: {excel_path} ({len(df)} rows)")
    else:
        excel_path = None
        print("⚠️ No data extracted in Stage 3")
    
    # Cleanup
    try:
        time.sleep(0.5)
        shutil.rmtree(preprocessed_dir)
        print("🧹 Cleaned up preprocessed files")
    except:
        pass
    
    return df, excel_path


###### MAIN FUNCTION ######
def main():
    parser = argparse.ArgumentParser(description='3-Stage Invoice Processing for F1 Score Analysis')
    parser.add_argument('--input', '-i', required=True, help='Input directory with invoice images')
    parser.add_argument('--output', '-o', default='./results', help='Output directory for Excel files')
    
    args = parser.parse_args()
    
    raw_images_dir = args.input
    output_dir = args.output
    
    # Validate input
    if not os.path.exists(raw_images_dir):
        print(f"❌ Error: Input directory '{raw_images_dir}' does not exist!")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get session number
    session_num = get_next_session_number(output_dir)
    
    print("\n" + "🎯"*30)
    print(f"📊 3-STAGE PROCESSING - SESSION {session_num:03d}")
    print("🎯"*30)
    print(f"📂 Input:  {raw_images_dir}")
    print(f"📁 Output: {output_dir}")
    print()
    
    # Process all 3 stages
    start_time = time.time()
    
    df1, excel1 = process_stage1_raw(raw_images_dir, output_dir, session_num)
    df2, excel2 = process_stage2_enhanced(raw_images_dir, output_dir, session_num)
    df3, excel3 = process_stage3_final(raw_images_dir, output_dir, session_num)
    
    elapsed = time.time() - start_time
    
    # Summary
    print("\n" + "="*60)
    print("✅ 3-STAGE PROCESSING COMPLETE!")
    print("="*60)
    print(f"⏱️  Total time: {elapsed:.2f} seconds")
    print()
    print("📊 Generated Files:")
    if excel1:
        print(f"   Stage 1: {os.path.basename(excel1)} ({len(df1)} rows)")
    if excel2:
        print(f"   Stage 2: {os.path.basename(excel2)} ({len(df2)} rows)")
    if excel3:
        print(f"   Stage 3: {os.path.basename(excel3)} ({len(df3)} rows)")
    print()
    print("📝 Next Steps:")
    print("   1. Manually verify invoices (create ground truth)")
    print("   2. Compare each stage with ground truth")
    print("   3. Calculate F1 scores")
    print("   4. Show improvement to client!")
    print()


if __name__ == "__main__":
    main()