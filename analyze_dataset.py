import os
from collections import Counter

# --- Cấu hình ---
# Đường dẫn đến thư mục labels gốc (chứa tất cả các file nhãn)
LABELS_DIR = 'archive/labels'
# Đường dẫn đến file chứa mã định danh của các lớp
CLASSES_FILE = 'archive/classes.txt'

# --- Chương trình chính ---
if __name__ == "__main__":
    print("Bắt đầu phân tích sự phân bổ của các loại biển báo...")

    # 1. Đọc danh sách tên các lớp (mã định danh)
    try:
        with open(CLASSES_FILE, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f.readlines()]
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file {CLASSES_FILE}")
        exit()
        
    print(f"Tổng số loại biển báo (lớp): {len(class_names)}")

    # 2. Đọc tất cả các file nhãn và đếm số lần xuất hiện của mỗi class_id
    all_class_ids = []
    label_files = [f for f in os.listdir(LABELS_DIR) if f.endswith('.txt')]

    for label_file in label_files:
        with open(os.path.join(LABELS_DIR, label_file), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    all_class_ids.append(class_id)
    
    # Sử dụng Counter để đếm số lần xuất hiện của mỗi class_id
    class_counts = Counter(all_class_ids)

    # 3. In kết quả ra màn hình, sắp xếp từ nhiều nhất đến ít nhất
    print("\n--- Thống kê số lần xuất hiện của từng loại biển báo ---")
    print(f"{'ID Lớp':<10} {'Mã Biển Báo':<25} {'Số Lượng':<10}")
    print("-" * 50)

    # Sắp xếp các mục theo số lượng giảm dần
    sorted_counts = sorted(class_counts.items(), key=lambda item: item[1], reverse=True)

    total_signs = 0
    for class_id, count in sorted_counts:
        # Lấy tên mã biển báo từ class_id
        if class_id < len(class_names):
            sign_name = class_names[class_id]
        else:
            sign_name = "KHONG XAC DINH"
        
        print(f"{class_id:<10} {sign_name:<25} {count:<10}")
        total_signs += count

    print("-" * 50)
    print(f"Tổng số biển báo được gán nhãn: {total_signs}")
    print(f"Số loại biển báo xuất hiện trong dữ liệu: {len(class_counts)}")