import os
import re
import json
import base64
import pandas as pd
import time
import shutil
import tempfile

from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from image_processor2 import process_images_in_folder
from ibm_watsonx_ai import APIClient
from concurrent.futures import ThreadPoolExecutor, as_completed
from env import project_id, api_url, api_key, model_id


##########################################
### CONFIGURATION
##########################################

API_KEY = api_key
SERVICE_URL = api_url
PROJECT_ID = project_id
MODEL_ID = model_id


##########################################
### WATSONX MODEL SETUP
##########################################

creds = Credentials(url=SERVICE_URL, api_key=API_KEY)
api_client = APIClient(creds)
api_client.set.default_project(PROJECT_ID)
model = ModelInference(api_client=api_client, model_id=MODEL_ID)

info = model.get_details()
print(f"✅ Connected to model: {info['model_id']}")

generation_params = {"max_tokens": 2048, "temperature": 0.2}

##########################################
### EXTRACTION PROMPT
##########################################

invoice_prompt = """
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


########################
### DATE EXTRACTION RULES ###
########################

You MUST extract the invoiceDate exactly as visible in the image.

1. DO NOT guess, infer, approximate, or auto-correct the year or month.
2. Extract the date ONLY if all 3 components (day, month, year) are clearly visible.
3. Allowed formats include:
   - DD/MM/YYYY
   - DD-MM-YYYY
   - DD.MM.YYYYms
   - YYYY-MM-DD
   - DD Month YYYY (e.g., 16 June 2025)
   - DD Mon YYYY (e.g., 24 Sept 2025)
   - DD MON YYYY (e.g., 25 NOV 2025)

4. Full month name or 3-letter month abbreviation are both valid.
   Valid examples:
   - 16 June 2025
   - 24 Sept 2025
   - 25 Nov 2025
   - 08 January 2024

5. If ANY part is missing (e.g., only "25", only "June 2025", only "25 June"), return "".

6. If the detected value is less than 8 characters, return "" automatically.

7. NEVER fabricate or infer the date.
   Examples of invalid behavior:
   - "25" → 2019   ❌
   - "23" → 2023   ❌
   - "24 Sept" → 24/09/2025  ❌
   - Missing year → guessing a year ❌

Return ONLY the date exactly as it appears in the invoice image.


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
      "itemAmount":"",
    }
  ]
}
"""

##########################################
### MODEL CALL FUNCTION
##########################################

def extract_invoice(image_path, prompt, retries=1):
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    mime = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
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
                print(f"⚠️ Retry {attempt+1} due to error: {e}")
                time.sleep(3)
            else:
                raise

    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    data = {}

    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end+1])
        except:
            alt = cleaned[start:end+1].replace("'", '"')
            try:
                data = json.loads(alt)
            except:
                print(f"⚠️ Failed JSON parse: {os.path.basename(image_path)}")

    if not isinstance(data.get("items", []), list):
        data["items"] = []

    data["Image_File"] = os.path.basename(image_path)
    return data


##########################################
### UTILITY
##########################################

def parse_amount(value):
    try:
        return float(re.sub(r"[^\d.]+", "", str(value))) if value else 0.0
    except:
        return 0.0


def get_next_excel_filename(base_dir="."):
    """Generate sequential filename like extracted_001.xlsx, extracted_002.xlsx, etc."""
    existing_files = [f for f in os.listdir(base_dir) if f.startswith("extracted_") and f.endswith(".xlsx")]
    
    if not existing_files:
        return os.path.join(base_dir, "extracted_001.xlsx")
    
    numbers = []
    for f in existing_files:
        match = re.search(r'extracted_(\d+)\.xlsx', f)
        if match:
            numbers.append(int(match.group(1)))
    
    next_num = max(numbers) + 1 if numbers else 1
    return os.path.join(base_dir, f"extracted_{next_num:03d}.xlsx")


##########################################
### MAIN PROCESS FUNCTION
##########################################

def process_invoices(raw_images_dir, output_dir="."):
    """
    Process invoices from a directory and return DataFrame and Excel path.
    
    Args:
        raw_images_dir: Directory containing raw invoice images
        output_dir: Directory where Excel files will be saved
        
    Returns:
        tuple: (DataFrame with Item_Details, path to generated Excel file)
    """
    # Create preprocessed directory
    preprocessed_dir = os.path.join(output_dir, "preprocessed_temp")
    
    # Clean up old preprocessed_temp if it exists
    if os.path.exists(preprocessed_dir):
        try:
            shutil.rmtree(preprocessed_dir)
        except Exception as e:
            print(f"⚠️ Warning: Could not remove old temp folder: {e}")
    
    os.makedirs(preprocessed_dir, exist_ok=True)
    
    print("🔧 Running Image Preprocessor...")
    process_images_in_folder(raw_images_dir, preprocessed_dir, scale_factor=1.5)
    print("✅ Preprocessing Completed!\n")
    
    # Get list of preprocessed images
    files = [
        os.path.join(preprocessed_dir, f)
        for f in os.listdir(preprocessed_dir)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    ]
    
    if not files:
        print("⚠️ No image files found.")
        return None, None

    results = []
    max_workers = min(6, len(files))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(extract_invoice, path, invoice_prompt, retries=1): path for path in files}
        for n, future in enumerate(as_completed(future_to_path), start=1):
            path = future_to_path[future]
            try:
                data = future.result()
                print(f"[✓{n}] Completed: {os.path.basename(path)} ({len(data.get('items', []))} items)")
                results.append(data)
            except Exception as e:
                print(f"[✗] Error processing {os.path.basename(path)}: {e}")

    expanded_rows = []

    for record in results:
        items = record.get("items", [])
        image_file = record.get("Image_File", "")
        invoice_number = record.get("invoiceNumber", "")
        invoice_date = record.get("invoiceDate", "")
        supplier_name = record.get("supplierName", "")
        gst_number = record.get("gstNumber", "")

        for item in items:
            # Clean description
            desc = str(item.get("description", ""))
            desc = re.sub(r"\bTVS\b", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?\s*\d{5,20}", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"IMEI\s*\d*\s*[:\-]?", "", desc, flags=re.IGNORECASE)
            desc = re.sub(r"\s{2,}", " ", desc).strip()
            item["description"] = desc

            # Tax processing
            def to_percent(val):
                try:
                    num = float(re.sub(r"[^\d.]+", "", str(val))) if val else 0.0
                    return num if 0 <= num <= 30 else 0.0
                except:
                    return 0.0

            sgst_p = to_percent(item.get("sgst", ""))
            cgst_p = to_percent(item.get("cgst", ""))
            igst_p = to_percent(item.get("igst", ""))

            combined_tax = sgst_p + cgst_p if sgst_p or cgst_p else igst_p
            item["tax"] = combined_tax

            # Calculate item amount
            rate = parse_amount(item.get("rate"))

            if rate > 0 and combined_tax > 0:
                final_amount = rate + (rate * combined_tax / 100)
            else:
                final_amount = rate

            item["itemAmount"] = round(final_amount, 2)

            expanded_rows.append({
                "Image_File": image_file,
                "invoiceNumber": invoice_number,
                "invoiceDate": invoice_date,
                "supplierName": supplier_name,
                "gstNumber": gst_number,
                **item
            })

    # Write to Excel
    excel_path = None
    df_items = None
    
    if expanded_rows:
        df_items = pd.DataFrame(expanded_rows)
        excel_path = get_next_excel_filename(output_dir)
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_items.to_excel(writer, index=False, sheet_name="Item_Details")

            wb = writer.book
            ws_items = writer.sheets["Item_Details"]

            from openpyxl.worksheet.table import Table, TableStyleInfo
            from openpyxl.utils import get_column_letter

            items_last_row = df_items.shape[0] + 1
            items_last_col = df_items.shape[1]
            items_range = f"A1:{get_column_letter(items_last_col)}{items_last_row}"

            table_items = Table(displayName="ItemDetailsTable", ref=items_range)

            style = TableStyleInfo(
                name="TableStyleMedium9",
                showRowStripes=True,
                showColumnStripes=False
            )
            table_items.tableStyleInfo = style

            ws_items.add_table(table_items)

        print(f"\n✅ Saved {len(df_items)} item rows to {excel_path}")
    else:
        print("⚠️ No invoice data extracted.")
    
    # Clean up preprocessed directory
    try:
        time.sleep(0.5)
        if os.path.exists(preprocessed_dir):
            shutil.rmtree(preprocessed_dir)
            print("🧹 Cleaned up temporary files")
    except Exception as e:
        print(f"⚠️ Warning: Could not clean up temp folder: {e}")
    
    return df_items, excel_path