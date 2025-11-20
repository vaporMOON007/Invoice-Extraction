import io
import os
import tempfile
import shutil
import streamlit as st
import pandas as pd
from PIL import Image
import base64

# Import your extraction logic
from main import process_invoices


st.set_page_config(page_title="Invoice Processing", layout="wide", initial_sidebar_state="expanded")

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state['processed_data'] = None
if 'uploaded_images' not in st.session_state:
    st.session_state['uploaded_images'] = []
if 'excel_path' not in st.session_state:
    st.session_state['excel_path'] = None
if 'comparison_mode' not in st.session_state:
    st.session_state['comparison_mode'] = False
if 'current_invoice_idx' not in st.session_state:
    st.session_state['current_invoice_idx'] = 0
if 'zoom_level' not in st.session_state:
    st.session_state['zoom_level'] = 100

# CSS Styling
st.markdown("""
<style>
    .main > div:first-child {
        padding-top: 0;
    }
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0 !important;
        margin-top: 0 !important;
        max-width: 100% !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: #f8f9fa;
        padding: 0.5rem 1rem;
        border-radius: 10px;
    }
    .stButton button {
        border-radius: 6px;
        font-weight: 500;
    }
    .data-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
    }
    .data-table th {
        background-color: #4472C4;
        color: white;
        padding: 10px;
        text-align: left;
        font-size: 0.9rem;
    }
    .data-table td {
        padding: 10px;
        border-bottom: 1px solid #ddd;
        font-size: 0.85rem;
    }
    .data-table tr:nth-child(even) {
        background-color: #f2f2f2;
    }
    .invoice-header {
        background-color: #f8f9fa;
        padding: 15px 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        position: relative;
    }
    .section-title {
        font-size: 1.5rem;
        font-weight: 600;
        margin: 30px 0 15px 0;
        color: #333;
        border-bottom: 2px solid #4472C4;
        padding-bottom: 8px;
    }
   .title-text {
        text-align: left !important;
        color: #4472C4;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        display: block;
        width: 100%;
    }
    .upload-info {
        background-color: #e3f2fd;
        padding: 12px 16px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 10px 0;
    }
    .success-box {
        background-color: #e8f5e9;
        padding: 12px 16px;
        border-radius: 8px;
        border-left: 4px solid #4caf50;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 12px 16px;
        border-radius: 8px;
        border-left: 4px solid #ff9800;
        margin: 10px 0;
    }
    .thumbnail-container {
        position: absolute;
        top: 15px;
        right: 20px;
        cursor: pointer;
    }
    .thumbnail-preview {
        width: 80px;
        height: 100px;
        object-fit: cover;
        border-radius: 6px;
        border: 2px solid #4472C4;
        transition: transform 0.2s;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .thumbnail-preview:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .thumbnail-label {
        text-align: center;
        font-size: 0.75rem;
        color: #4472C4;
        font-weight: 600;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)


def validate_file(uploaded_file):
    """Validate uploaded file format and size"""
    # Check file extension
    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
    if file_ext not in ['.jpg', '.jpeg', '.png']:
        return False, f"❌ Invalid format: {uploaded_file.name}. Only JPG and PNG are supported."
    
    # Check file size (minimum 400KB = 400 * 1024 bytes)
    file_size_kb = uploaded_file.size / 1024
    if file_size_kb < 50:
        return False, f"❌ File too small: {uploaded_file.name} ({file_size_kb:.2f} KB). Minimum size is 50KB."
    
    return True, None


def save_uploaded_files(uploaded_files):
    """Save uploaded files to temporary directory and return path"""
    temp_dir = tempfile.mkdtemp()
    
    valid_files = []
    errors = []
    
    for uploaded_file in uploaded_files:
        is_valid, error_msg = validate_file(uploaded_file)
        
        if is_valid:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            valid_files.append(uploaded_file)
        else:
            errors.append(error_msg)
    
    return temp_dir, valid_files, errors


def get_image_base64(img):
    """Convert PIL Image to base64 for HTML display"""
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def show_comparison_modal():
    """Display comparison modal with image and data side by side"""
    if not st.session_state['comparison_mode']:
        return
    
    df = st.session_state['processed_data']
    images = st.session_state['uploaded_images']
    idx = st.session_state['current_invoice_idx']
    
    # Get unique invoices
    unique_invoices = df['invoiceNumber'].unique()
    current_invoice_num = unique_invoices[idx]
    invoice_data = df[df['invoiceNumber'] == current_invoice_num]
    
    # Find matching image
    first_row = invoice_data.iloc[0]
    image_file = first_row['Image_File']
    
    # Find the original uploaded image
    current_image = None
    current_image_name = None
    for img_name, img in images:
        # Match by checking if image filename is in the Image_File field
        if img_name.replace('.jpg', '').replace('.png', '').replace('.jpeg', '') in image_file:
            current_image = img
            current_image_name = img_name
            break
    
    if current_image is None and images:
        current_image = images[idx % len(images)][1]
        current_image_name = images[idx % len(images)][0]
    
    # Modal header with navigation
    col1, col2, col3, col4, col5 = st.columns([1, 1, 3, 1, 1])
    
    with col1:
        if st.button("⬅️ Previous", disabled=(idx == 0), key="prev_invoice"):
            st.session_state['current_invoice_idx'] = idx - 1
            st.session_state['zoom_level'] = 100
            st.rerun()
    
    with col2:
        if st.button("Next ➡️", disabled=(idx == len(unique_invoices) - 1), key="next_invoice"):
            st.session_state['current_invoice_idx'] = idx + 1
            st.session_state['zoom_level'] = 100
            st.rerun()
    
    with col3:
        st.markdown(f"<h3 style='text-align: center; color: #4472C4;'>📊 Comparing Invoice {idx + 1} of {len(unique_invoices)}</h3>", unsafe_allow_html=True)
    
    with col5:
        if st.button("❌ Exit Compare", type="primary", key="exit_compare"):
            st.session_state['comparison_mode'] = False
            st.session_state['zoom_level'] = 100
            st.rerun()
    
    st.markdown("---")
    
    # Split screen: Image on left, Data on right
    left_col, right_col = st.columns([1, 1])
    
    with left_col:
        st.markdown("### 📄 Original Invoice")
        st.markdown(f"**File:** {current_image_name}")
        
        # Zoom controls
        zoom_col1, zoom_col2, zoom_col3, zoom_col4 = st.columns([1, 1, 1, 2])
        with zoom_col1:
            if st.button("🔍 Zoom In", key="zoom_in"):
                st.session_state['zoom_level'] = min(st.session_state['zoom_level'] + 20, 200)
                st.rerun()
        with zoom_col2:
            if st.button("🔍 Zoom Out", key="zoom_out"):
                st.session_state['zoom_level'] = max(st.session_state['zoom_level'] - 20, 50)
                st.rerun()
        with zoom_col3:
            if st.button("↺ Reset", key="zoom_reset"):
                st.session_state['zoom_level'] = 100
                st.rerun()
        with zoom_col4:
            st.markdown(f"**Zoom: {st.session_state['zoom_level']}%**")
        
        # Display image with zoom
        if current_image:
            # Calculate new size based on zoom
            orig_width, orig_height = current_image.size
            zoom_factor = st.session_state['zoom_level'] / 100
            new_width = int(orig_width * zoom_factor)
            
            st.image(current_image, use_container_width=(st.session_state['zoom_level'] == 100), width=new_width if st.session_state['zoom_level'] != 100 else None)
    
    with right_col:
        st.markdown("### 📊 Extracted Data")
        
        # Invoice header
        st.markdown(f"""
        <div class="invoice-header">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                <div>
                    <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Invoice Number</div>
                    <div style="font-size: 1.1rem; font-weight: 500;">{first_row['invoiceNumber']}</div>
                </div>
                <div>
                    <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Invoice Date</div>
                    <div style="font-size: 1.1rem; font-weight: 500;">{first_row['invoiceDate']}</div>
                </div>
                <div>
                    <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Supplier Name</div>
                    <div style="font-size: 1.1rem; font-weight: 500;">{first_row['supplierName']}</div>
                </div>
                <div>
                    <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">GST Number</div>
                    <div style="font-size: 1.1rem; font-weight: 500;">{first_row['gstNumber']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display line items
        st.markdown("#### 📋 Line Items")
        display_df = invoice_data[[
            'itemNo', 'description', 'quantity', 'rate', 
            'sgst', 'cgst', 'igst', 'tax', 'itemAmount'
        ]].copy()
        
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=400,
            column_config={
                "itemNo": st.column_config.NumberColumn("Item #", width="small"),
                "description": st.column_config.TextColumn("Description", width="large"),
                "quantity": st.column_config.TextColumn("Quantity", width="small"),
                "rate": st.column_config.TextColumn("Rate", width="small"),
                "sgst": st.column_config.TextColumn("SGST", width="small"),
                "cgst": st.column_config.TextColumn("CGST", width="small"),
                "igst": st.column_config.TextColumn("IGST", width="small"),
                "tax": st.column_config.TextColumn("Tax %", width="small"),
                "itemAmount": st.column_config.TextColumn("Amount", width="small")
            }
        )


# Header
col1, col2 = st.columns([1, 3])
with col2:
    st.markdown('<h1 class="title-text">Invoice Processing</h1>', unsafe_allow_html=True)

# Sidebar for file upload
with st.sidebar:
    st.header("📤 Upload Invoices")
    
    uploaded_files = st.file_uploader(
        "Select invoice images",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True,
        help="Upload JPG or PNG images (minimum 400KB)"
    )
    
    if uploaded_files:
        st.markdown('<div class="upload-info">📊 Files uploaded: <strong>{}</strong></div>'.format(len(uploaded_files)), unsafe_allow_html=True)
        
        if st.button("🚀 Process Invoices", type="primary"):
            with st.spinner("Processing invoices..."):
                # Save uploaded files
                temp_dir, valid_files, errors = save_uploaded_files(uploaded_files)
                
                # Display errors if any
                if errors:
                    for error in errors:
                        st.error(error)
                
                if valid_files:
                    try:
                        # Process invoices
                        df, excel_path = process_invoices(temp_dir, output_dir=".")
                        
                        if df is not None and not df.empty:
                            st.session_state['processed_data'] = df
                            st.session_state['excel_path'] = excel_path
                            st.session_state['uploaded_images'] = [
                                (f.name, Image.open(f)) for f in valid_files
                            ]
                            st.session_state['comparison_mode'] = False
                            st.session_state['current_invoice_idx'] = 0
                            st.success(f"✅ Processed {len(valid_files)} invoices successfully!")
                            st.rerun()
                        else:
                            st.error("❌ No data extracted from invoices.")
                    except Exception as e:
                        st.error(f"❌ Error processing invoices: {str(e)}")
                        import traceback
                        st.error(f"Details: {traceback.format_exc()}")
                    finally:
                        # Cleanup temp directory with retry
                        import time
                        try:
                            time.sleep(1)  # Wait for file handles to release
                            if os.path.exists(temp_dir):
                                shutil.rmtree(temp_dir)
                        except Exception as cleanup_error:
                            # Non-critical, just warn
                            print(f"Warning: Could not cleanup temp_dir: {cleanup_error}")
                            pass
                else:
                    st.warning("⚠️ No valid files to process.")
    
    # Reset button
    if st.session_state['processed_data'] is not None:
        st.markdown("---")
        if st.button("🔄 Reset Session"):
            st.session_state['processed_data'] = None
            st.session_state['uploaded_images'] = []
            st.session_state['excel_path'] = None
            st.session_state['comparison_mode'] = False
            st.session_state['current_invoice_idx'] = 0
            st.rerun()

# Show comparison modal if active
if st.session_state.get('comparison_mode', False):
    show_comparison_modal()
else:
    # Main content tabs (only show when NOT in comparison mode)
    tab1, tab2 = st.tabs(["📄 Extracted Data", "🖼️ Original Documents"])
    
    with tab1:
        if st.session_state['processed_data'] is not None:
            df = st.session_state['processed_data']
            images = st.session_state['uploaded_images']
            
            # Display summary
            st.markdown(f'<div class="success-box">✅ <strong>Total Records:</strong> {len(df)} | <strong>Excel File:</strong> {os.path.basename(st.session_state["excel_path"])}</div>', unsafe_allow_html=True)
            
            # Group by invoice for better display
            unique_invoices = df['invoiceNumber'].unique()
            
            st.markdown('<h2 class="section-title">📊 Invoice Details</h2>', unsafe_allow_html=True)
            
            for invoice_idx, invoice_num in enumerate(unique_invoices):
                invoice_data = df[df['invoiceNumber'] == invoice_num]
                first_row = invoice_data.iloc[0]
                
                # Find matching thumbnail
                image_file = first_row['Image_File']
                thumbnail_img = None
                for img_name, img in images:
                    if img_name.replace('.jpg', '').replace('.png', '').replace('.jpeg', '') in image_file:
                        thumbnail_img = img
                        break
                
                if thumbnail_img is None and images:
                    thumbnail_img = images[invoice_idx % len(images)][1]
                
                # Container for invoice with thumbnail
                col_main, col_thumb = st.columns([5, 1])
                
                with col_main:
                    # Invoice header
                    st.markdown(f"""
                    <div class="invoice-header">
                        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 15px; padding-right: 100px;">
                            <div>
                                <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Invoice Number</div>
                                <div style="font-size: 1.1rem; font-weight: 500;">{first_row['invoiceNumber']}</div>
                            </div>
                            <div>
                                <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Invoice Date</div>
                                <div style="font-size: 1.1rem; font-weight: 500;">{first_row['invoiceDate']}</div>
                            </div>
                            <div>
                                <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">Supplier Name</div>
                                <div style="font-size: 1.1rem; font-weight: 500;">{first_row['supplierName']}</div>
                            </div>
                            <div>
                                <div style="font-weight: 600; color: #4472C4; font-size: 0.9rem;">GST Number</div>
                                <div style="font-size: 1.1rem; font-weight: 500;">{first_row['gstNumber']}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_thumb:
                    if thumbnail_img:
                        # Create thumbnail
                        # thumb = thumbnail_img.copy()
                        # thumb.thumbnail((80, 100))
                        
                        # Display with click handler
                        if st.button("🔍", key=f"compare_{invoice_idx}", help="Click to compare with original"):
                            st.session_state['comparison_mode'] = True
                            st.session_state['current_invoice_idx'] = invoice_idx
                            st.session_state['zoom_level'] = 100
                            st.rerun()
                        
                        # st.image(thumb, caption="View", use_container_width=True)
                
                # Display line items
                display_df = invoice_data[[
                    'itemNo', 'description', 'quantity', 'rate', 
                    'sgst', 'cgst', 'igst', 'tax', 'itemAmount'
                ]].copy()
                
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "itemNo": st.column_config.NumberColumn("Item #", width="small"),
                        "description": st.column_config.TextColumn("Description", width="large"),
                        "quantity": st.column_config.TextColumn("Quantity", width="small"),
                        "rate": st.column_config.TextColumn("Rate", width="small"),
                        "sgst": st.column_config.TextColumn("SGST", width="small"),
                        "cgst": st.column_config.TextColumn("CGST", width="small"),
                        "igst": st.column_config.TextColumn("IGST", width="small"),
                        "tax": st.column_config.TextColumn("Tax %", width="small"),
                        "itemAmount": st.column_config.TextColumn("Amount", width="small")
                    }
                )
                
                st.markdown("---")
            
            # Download button
            st.markdown("### 📥 Download Options")
            col1, col2 = st.columns(2)
            
            with col1:
                # Excel download
                if st.session_state['excel_path'] and os.path.exists(st.session_state['excel_path']):
                    with open(st.session_state['excel_path'], 'rb') as f:
                        excel_data = f.read()
                    
                    st.download_button(
                        label="📥 Download Excel",
                        data=excel_data,
                        file_name=os.path.basename(st.session_state['excel_path']),
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
        else:
            st.markdown('<div>Please upload invoices from the sidebar.</div>', unsafe_allow_html=True)
    
    with tab2:
        if st.session_state['uploaded_images']:
            st.markdown('<h2 class="section-title">🖼️ Uploaded Invoice Images</h2>', unsafe_allow_html=True)
            
            # Display as thumbnail grid
            cols_per_row = 4
            images = st.session_state['uploaded_images']
            
            for i in range(0, len(images), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(images):
                        filename, img = images[i + j]
                        with col:
                            st.image(img, caption=filename, use_container_width=True)
        else:
            st.markdown('<div class="warning-box">⚠️ <strong>No images uploaded yet.</strong> Please upload invoices from the sidebar.</div>', unsafe_allow_html=True)