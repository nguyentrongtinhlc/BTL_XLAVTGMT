import os
import random
import shutil

# --- Cấu hình đường dẫn ---
DATA_ROOT = 'archive' # Thư mục gốc chứa images và labels
IMAGES_DIR = os.path.join(DATA_ROOT, 'images')
LABELS_DIR = os.path.join(DATA_ROOT, 'labels')

# Thư mục đích sẽ được tạo
OUTPUT_DIR = os.path.join(DATA_ROOT, 'yolo_dataset_split') # Tên thư mục mới sẽ chứa dữ liệu đã chia

# Tỷ lệ chia dữ liệu
TRAIN_RATIO = 0.7  # 70% cho tập huấn luyện
VAL_RATIO = 0.15   # 15% cho tập kiểm định (validation)
TEST_RATIO = 0.15  # 15% cho tập kiểm tra (test)

if (TRAIN_RATIO + VAL_RATIO + TEST_RATIO) != 1.0:
    print("Cảnh báo: Tổng các tỷ lệ không phải là 1.0. Vui lòng điều chỉnh.")
    exit()

# --- Chương trình chính ---
if __name__ == "__main__":
    print("Bắt đầu chia tập dữ liệu...")

    # 1. Lấy danh sách tất cả các file ảnh
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"Không tìm thấy file ảnh nào trong thư mục: {IMAGES_DIR}. Vui lòng kiểm tra.")
        exit()
        
    print(f"Tổng số ảnh được tìm thấy: {len(image_files)}")

    # 2. Xáo trộn danh sách ảnh để đảm bảo tính ngẫu nhiên
    random.shuffle(image_files)

    # 3. Tính toán số lượng ảnh cho mỗi tập
    num_images = len(image_files)
    num_train = int(num_images * TRAIN_RATIO)
    num_val = int(num_images * VAL_RATIO)
    num_test = num_images - num_train - num_val # Số còn lại cho tập test

    # 4. Chia danh sách ảnh
    train_files = image_files[:num_train]
    val_files = image_files[num_train : num_train + num_val]
    test_files = image_files[num_train + num_val :]

    print(f"Số lượng ảnh cho tập huấn luyện: {len(train_files)}")
    print(f"Số lượng ảnh cho tập kiểm định: {len(val_files)}")
    print(f"Số lượng ảnh cho tập kiểm tra: {len(test_files)}")

    # 5. Tạo cấu trúc thư mục đầu ra
    # Tạo thư mục gốc output
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR) # Xóa thư mục cũ nếu có
    os.makedirs(OUTPUT_DIR)
    print(f"Đã tạo thư mục đầu ra: {OUTPUT_DIR}")

    # Tạo các thư mục con cho images và labels trong mỗi tập
    for subset in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', subset), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', subset), exist_ok=True)
        print(f"Đã tạo thư mục con cho {subset}")

    # 6. Sao chép các file vào thư mục đích
    def copy_files(file_list, subset_name):
        print(f"Đang sao chép file cho tập {subset_name}...")
        for img_filename in file_list:
            img_id = os.path.splitext(img_filename)[0] # Lấy tên file không có đuôi mở rộng
            label_filename = f"{img_id}.txt"

            src_img_path = os.path.join(IMAGES_DIR, img_filename)
            src_label_path = os.path.join(LABELS_DIR, label_filename)

            dst_img_path = os.path.join(OUTPUT_DIR, 'images', subset_name, img_filename)
            dst_label_path = os.path.join(OUTPUT_DIR, 'labels', subset_name, label_filename)
            
            # Sao chép ảnh
            shutil.copy(src_img_path, dst_img_path)
            
            # Sao chép nhãn (nếu tồn tại)
            if os.path.exists(src_label_path):
                shutil.copy(src_label_path, dst_label_path)
            else:
                print(f"Cảnh báo: Không tìm thấy file nhãn {label_filename} cho ảnh {img_filename}. Bỏ qua nhãn này.")

    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    copy_files(test_files, 'test')

    print("\nHoàn tất chia tập dữ liệu. Cấu trúc thư mục đầu ra:")
    print(f"{OUTPUT_DIR}/")
    print(f"├── images/")
    print(f"│   ├── train/")
    print(f"│   ├── val/")
    print(f"│   └── test/")
    print(f"└── labels/")
    print(f"    ├── train/")
    print(f"    ├── val/")
    print(f"    └── test/")

    print("\nBạn có thể kiểm tra thư mục 'yolo_dataset_split' trong thư mục 'archive' của bạn.")