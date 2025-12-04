import os
import shutil
from ultralytics import YOLO
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# --- CẤU HÌNH ---
# Đường dẫn đến mô hình đã huấn luyện
MODEL_PATH = 'runs/detect/traffic_sign_detection2/weights/best.pt'

# Đường dẫn đến thư mục chứa ảnh kiểm tra (test set)
TEST_IMAGES_DIR = 'archive/yolo_dataset_split/images/test'

# Thư mục để lưu các kết quả tốt nhất
OUTPUT_DIR = 'best_detection_examples'

# Số lượng ví dụ tốt nhất cho MỖI LOẠI biển báo mà bạn muốn tìm
NUM_BEST_EXAMPLES_PER_CLASS = 1 

# Ngưỡng tin cậy tối thiểu để một nhận dạng được xem xét
MIN_CONFIDENCE = 0.75 # Chỉ xem xét các nhận dạng có độ tin cậy > 75%

# Cấu hình font
FONT_PATH = 'VN/arial.ttf'
FONT_SIZE = 20

# --- CHƯƠNG TRÌNH CHÍNH ---
if __name__ == "__main__":
    print("Bắt đầu tìm kiếm các ví dụ nhận dạng tốt nhất...")

    # 1. Tải mô hình
    if not os.path.exists(MODEL_PATH):
        exit(f"Lỗi: Không tìm thấy file mô hình tại {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 2. Tạo thư mục đầu ra
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR) # Xóa thư mục cũ để làm mới
    os.makedirs(OUTPUT_DIR)
    print(f"Đã tạo thư mục đầu ra: {OUTPUT_DIR}")

    # 3. Chuẩn bị cấu trúc để lưu các kết quả tốt nhất
    # Cấu trúc: {class_id: [(confidence, image_path, box), ...]}
    best_results = {}

    # 4. Duyệt qua tất cả ảnh trong tập test và thực hiện nhận dạng
    test_images = [f for f in os.listdir(TEST_IMAGES_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    print(f"Đang quét {len(test_images)} ảnh trong tập kiểm tra...")
    for i, image_name in enumerate(test_images):
        image_path = os.path.join(TEST_IMAGES_DIR, image_name)
        
        # In tiến trình
        print(f"  - Đang xử lý ảnh {i+1}/{len(test_images)}: {image_name}", end='\r')

        results = model.predict(source=image_path, conf=MIN_CONFIDENCE, verbose=False)
        result = results[0]

        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            
            if class_id not in best_results:
                best_results[class_id] = []
            
            # Lưu (độ tin cậy, đường dẫn ảnh, thông tin hộp giới hạn)
            best_results[class_id].append((confidence, image_path, box))

    print("\nĐã quét xong. Đang lọc và lưu kết quả tốt nhất...")

    # 5. Lọc và lưu các ảnh tốt nhất cho mỗi lớp
    num_saved = 0
    for class_id, detections in best_results.items():
        # Sắp xếp các nhận dạng của lớp này theo độ tin cậy giảm dần
        detections.sort(key=lambda x: x[0], reverse=True)
        
        # Lấy N ví dụ tốt nhất
        top_detections = detections[:NUM_BEST_EXAMPLES_PER_CLASS]

        for confidence, image_path, box in top_detections:
            class_name = model.names[class_id]
            
            # Tạo tên file đầu ra rõ ràng
            output_filename = f"{class_name.replace('*','_')}_conf_{confidence:.2f}.jpg"
            output_path = os.path.join(OUTPUT_DIR, output_filename)

            # Vẽ kết quả lên ảnh và lưu lại
            image_pil = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image_pil)
            font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
            
            x1, y1, x2, y2 = [int(c) for c in box.xyxy[0]]
            label = f"{class_name} {confidence:.2f}"
            
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
            bbox = draw.textbbox((x1, y1 - FONT_SIZE - 10), label, font=font)
            draw.rectangle(bbox, fill="lime")
            draw.text((bbox[0] + 2, bbox[1]), label, font=font, fill="black")
            
            # Lưu ảnh kết quả
            image_pil.save(output_path)
            num_saved += 1

    print("-" * 50)
    print("HOÀN TẤT!")
    print(f"Đã tìm và lưu {num_saved} ví dụ tốt nhất vào thư mục '{OUTPUT_DIR}'.")
    print("Hãy kiểm tra thư mục đó để xem các ảnh sắc nét nhất.")