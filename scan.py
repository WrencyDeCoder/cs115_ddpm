import cv2
import numpy as np
import os
import glob

# ================= CONFIG =================
INPUT_DIR = "thinh_04"  # Thư mục chứa ảnh đầu vào
OUT_DIR = "extracted_chars"
OUT_SIZE = 28
PADDING = 2
MIN_CHAR_AREA = 20
MAX_CHAR_AREA = 190

# NHẬP SỐ HÀNG CHO TỪNG CHỮ CÁI (theo thứ tự từ trên xuống)
print("Nhập số hàng cho từng ký tự theo thứ tự từ trên xuống (tổng phải = 33 hàng, mỗi ảnh có 23 cột):")
CHAR_ROWS = {}
char_order = ['a_breve', 'a_circumflex', 'd_stroke', 'e_circumflex', 'o_circumflex', 'o_horn', 'u_horn']
for char_name in char_order:
    while True:
        try:
            num_rows = int(input(f"  {char_name}: "))
            if num_rows > 0:
                CHAR_ROWS[char_name] = num_rows
                break
            else:
                print("    ⚠️  Số hàng phải > 0")
        except ValueError:
            print("    ⚠️  Vui lòng nhập số nguyên")

# Kiểm tra tổng số hàng
total_rows = sum(CHAR_ROWS.values())
if total_rows != 33:
    print(f"\n⚠️  WARNING: Tổng số hàng là {total_rows}, khác 33!")
    response = input("Tiếp tục? (y/n): ")
    if response.lower() != 'y':
        exit()
else:
    print(f"\n✓ Tổng số hàng: {total_rows}")

print(f"\n{'='*60}")
# ==========================================

def preprocess_cell(cell):
    """Xử lý ô nhẹ nhàng để giữ nét chữ"""
    h, w = cell.shape
    
    # Loại bỏ viền nhẹ
    border = 7
    cell = cell.copy()
    cell[0:border, :] = 0
    cell[:, 0:border] = 0
    cell[h-border:h, :] = 0
    cell[:, w-border:w] = 0
    
    # Chỉ dùng close để nối nét
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cell = cv2.morphologyEx(cell, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    return cell

def mnist_style_resize(img, size=28, padding=3, blur_strength=0.37):
    """Resize với anti-aliasing và blur nhẹ"""
    coords = cv2.findNonZero(img)
    if coords is None:
        return None
    
    x, y, w, h = cv2.boundingRect(coords)
    
    # Thêm margin nhỏ
    margin = 2
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(img.shape[1] - x, w + 2*margin)
    h = min(img.shape[0] - y, h + 2*margin)
    
    char = img[y:y+h, x:x+w]
    
    # Tính scale
    max_dim = size - 2 * padding
    scale = min(max_dim / w, max_dim / h)
    
    # Không scale up quá nhiều
    if scale > 1.2:
        scale = 1.2
    
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    
    # Resize với anti-aliasing
    if scale < 1.0:
        char_resized = cv2.resize(char, (new_w, new_h), 
                                   interpolation=cv2.INTER_AREA)
    else:
        char_resized = cv2.resize(char, (new_w, new_h), 
                                   interpolation=cv2.INTER_CUBIC)
    
    # Normalize
    if char_resized.max() > 0:
        char_resized = (char_resized.astype(np.float32) / char_resized.max() * 255).astype(np.uint8)
    
    # Center trong canvas
    canvas = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - new_h) // 2
    x_offset = (size - new_w) // 2
    
    canvas[y_offset:y_offset+new_h, 
           x_offset:x_offset+new_w] = char_resized
    
    # Gaussian blur
    kernel_size = 3
    canvas = cv2.GaussianBlur(canvas, (kernel_size, kernel_size), blur_strength)
    
    # Normalize lại
    if canvas.max() > 0:
        canvas = (canvas.astype(np.float32) / canvas.max() * 255).astype(np.uint8)
    
    return canvas

def extract_grid_from_image(img_path, writer_name, row_idx, col_idx, char_name):
    """Xử lý một ảnh grid và trích xuất các ký tự"""
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"  ⚠️  Cannot read: {img_path}")
        return 0, 0
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Threshold
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Detect grid lines
    H, W = bw.shape
    
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (W // 20, 1))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel_h, iterations=1)
    
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 20))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel_v, iterations=1)
    
    grid = cv2.add(h_lines, v_lines)
    grid = cv2.dilate(grid, np.ones((2,2), np.uint8), iterations=1)
    
    # Find grid bounding box
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
    else:
        x, y, w, h = 0, 0, W, H
    
    # Detect lines positions
    table_grid = grid[y:y+h, x:x+w]
    
    # Horizontal lines
    h_proj = np.sum(table_grid, axis=1)
    h_threshold = np.max(h_proj) * 0.4
    h_peaks = []
    
    for i in range(1, len(h_proj)-1):
        if h_proj[i] > h_threshold and h_proj[i] > h_proj[i-1] and h_proj[i] > h_proj[i+1]:
            h_peaks.append(i)
    
    h_lines_pos = [y]
    if h_peaks:
        groups = [[h_peaks[0]]]
        for peak in h_peaks[1:]:
            if peak - groups[-1][-1] < 15:
                groups[-1].append(peak)
            else:
                groups.append([peak])
        
        for group in groups:
            h_lines_pos.append(int(np.mean(group)) + y)
    
    h_lines_pos.append(y + h)
    
    # Vertical lines
    v_proj = np.sum(table_grid, axis=0)
    v_threshold = np.max(v_proj) * 0.4
    v_peaks = []
    
    for i in range(1, len(v_proj)-1):
        if v_proj[i] > v_threshold and v_proj[i] > v_proj[i-1] and v_proj[i] > v_proj[i+1]:
            v_peaks.append(i)
    
    v_lines_pos = [x]
    if v_peaks:
        groups = [[v_peaks[0]]]
        for peak in v_peaks[1:]:
            if peak - groups[-1][-1] < 15:
                groups[-1].append(peak)
            else:
                groups.append([peak])
        
        for group in groups:
            v_lines_pos.append(int(np.mean(group)) + x)
    
    v_lines_pos.append(x + w)
    
    detected_rows = len(h_lines_pos) - 1
    detected_cols = len(v_lines_pos) - 1
    
    # Remove grid và extract cells
    chars_only = cv2.subtract(bw, grid)
    
    saved_count = 0
    skipped_count = 0
    
    # Tạo thư mục output cho char này
    char_out_dir = os.path.join(OUT_DIR, char_name)
    os.makedirs(char_out_dir, exist_ok=True)
    
    # Process từng cell
    for i in range(min(detected_rows, 33)):
        for j in range(min(detected_cols, 23)):
            y1, y2 = h_lines_pos[i], h_lines_pos[i+1]
            x1, x2 = v_lines_pos[j], v_lines_pos[j+1]
            
            cell = chars_only[y1:y2, x1:x2].copy()
            cell = preprocess_cell(cell)
            
            area = cv2.countNonZero(cell)
            if area < MIN_CHAR_AREA or area > MAX_CHAR_AREA:
                skipped_count += 1
                continue
            
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                cell, connectivity=8
            )
            
            if num_labels < 2:
                skipped_count += 1
                continue
            
            min_component_area = 10
            cell_clean = np.zeros_like(cell)
            for comp_id in range(1, num_labels):
                if stats[comp_id, cv2.CC_STAT_AREA] >= min_component_area:
                    cell_clean[labels == comp_id] = 255
            
            if cv2.countNonZero(cell_clean) < MIN_CHAR_AREA:
                skipped_count += 1
                continue
            
            char_img = mnist_style_resize(cell_clean, OUT_SIZE, PADDING)
            
            if char_img is not None:
                # Format: [writer]_[cell_row]_[cell_col]_[grid_row]_[grid_col].png
                filename = f"{writer_name}_{row_idx:02d}_{col_idx:02d}_{i:02d}_{j:02d}.png"
                out_path = os.path.join(char_out_dir, filename)
                cv2.imwrite(out_path, char_img)
                saved_count += 1
    
    return saved_count, skipped_count

# ==================== MAIN ====================

# Tìm tất cả ảnh trong input directory (chỉ trong folder gốc)
image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
all_images = []

for pattern in image_patterns:
    all_images.extend(glob.glob(os.path.join(INPUT_DIR, pattern)))

if not all_images:
    print(f"⚠️  Không tìm thấy ảnh nào trong '{INPUT_DIR}'")
    exit()

print(f"Tìm thấy {len(all_images)} ảnh\n")

# Tạo thư mục output
os.makedirs(OUT_DIR, exist_ok=True)

# Tạo mapping từ row index sang char type
row_to_char = {}
current_row = 1
for char_name, num_rows in CHAR_ROWS.items():
    for i in range(num_rows):
        row_to_char[current_row + i] = char_name
    current_row += num_rows

# Statistics
total_stats = {char_name: {'saved': 0, 'skipped': 0} for char_name in CHAR_ROWS.keys()}

# Process từng ảnh
for img_path in sorted(all_images):
    # Lấy tên file (không có extension)
    filename = os.path.splitext(os.path.basename(img_path))[0]
    
    # Parse filename để lấy writer_name, row, col
    # Format mong đợi: [name]_row-[row]-column-[col]
    # Ví dụ: thinh_row-1-column-1.jpg
    try:
        # Tìm vị trí của "row-" và "column-"
        if 'row-' not in filename or 'column-' not in filename:
            print(f"⚠️  Skip: {filename} (format phải là [name]_row-[row]-column-[col])")
            continue
        
        # Tách name và phần row-column
        row_pos = filename.find('row-')
        writer_name = filename[:row_pos].rstrip('_')
        
        # Extract row number
        row_start = row_pos + 4  # sau "row-"
        row_end = filename.find('-column-')
        row_idx = int(filename[row_start:row_end])
        
        # Extract column number
        col_start = row_end + 8  # sau "-column-"
        col_idx = int(filename[col_start:])
        
        # Xác định char_name từ row_idx
        if row_idx not in row_to_char:
            print(f"⚠️  Skip: {filename} (row {row_idx} không hợp lệ, phải từ 1-{current_row-1})")
            continue
        
        char_name = row_to_char[row_idx]
        
    except Exception as e:
        print(f"⚠️  Skip: {filename} (không parse được: {e})")
        continue
    
    print(f"Processing: {filename} -> {char_name} ({writer_name}_row{row_idx}_col{col_idx})")
    
    saved, skipped = extract_grid_from_image(img_path, writer_name, row_idx, col_idx, char_name)
    
    total_stats[char_name]['saved'] += saved
    total_stats[char_name]['skipped'] += skipped
    
    print(f"  ✓ Saved: {saved}, Skipped: {skipped}\n")

# ==================== SUMMARY ====================
print(f"\n{'='*60}")
print("FINAL SUMMARY:")
print(f"{'='*60}")

grand_total_saved = 0
grand_total_skipped = 0

for char_name in CHAR_ROWS.keys():
    saved = total_stats[char_name]['saved']
    skipped = total_stats[char_name]['skipped']
    
    grand_total_saved += saved
    grand_total_skipped += skipped
    
    print(f"{char_name:15s}: {saved:5d} saved, {skipped:5d} skipped")

print(f"{'='*60}")
print(f"TOTAL          : {grand_total_saved:5d} saved, {grand_total_skipped:5d} skipped")
if grand_total_saved + grand_total_skipped > 0:
    print(f"Success rate   : {100*grand_total_saved/(grand_total_saved+grand_total_skipped):.1f}%")
print(f"\n✓ Output saved to '{OUT_DIR}/' with subdirectories for each character")