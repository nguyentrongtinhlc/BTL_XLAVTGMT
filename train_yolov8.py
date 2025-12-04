from ultralytics import YOLO
import os

# --- Cấu hình đường dẫn và tham số huấn luyện ---
DATA_YAML_PATH = 'archive/data.yaml' 

# ## <<< THAY ĐỔI: Sử dụng mô hình lớn hơn một chút để có độ chính xác tốt hơn
# 'yolov8s.pt' (small) là một sự cân bằng tốt giữa tốc độ và độ chính xác.
MODEL_NAME = 'yolov8s.pt' 

# ## <<< THAY ĐỔI: Tăng số epochs để mô hình có đủ thời gian học từ dữ liệu đã được tăng cường
# Dữ liệu tăng cường làm cho việc học khó hơn, nên cần nhiều thời gian hơn.
EPOCHS = 100 

IMAGE_SIZE = 640 
BATCH_SIZE = 16 

# ## <<< THAY ĐỔI: Đặt tên mới để không ghi đè lên kết quả huấn luyện của mô hình CŨ
PROJECT_NAME = 'traffic_sign_model_IMPROVED' 

# --- Chương trình chính ---
if __name__ == "__main__":
    print("Bắt đầu huấn luyện MÔ HÌNH MỚI với tăng cường dữ liệu...")

    model = YOLO(MODEL_NAME) 

    if not os.path.exists(DATA_YAML_PATH):
        print(f"Lỗi: Không tìm thấy file data.yaml tại {DATA_YAML_PATH}. Vui lòng kiểm tra đường dẫn.")
        exit()

    results = model.train(
        data=DATA_YAML_PATH,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        name=PROJECT_NAME,
        
        # ## <<< THÊM MỚI: Các tham số tăng cường dữ liệu (Data Augmentation) >>>
        degrees=10,      # Xoay ảnh ngẫu nhiên trong khoảng +/- 10 độ
        translate=0.1,   # Dịch chuyển ảnh ngẫu nhiên theo chiều ngang và dọc 10%
        scale=0.1,       # Phóng to hoặc thu nhỏ ảnh ngẫu nhiên 10%
        fliplr=0.5,      # Lật ảnh theo chiều ngang với xác suất 50%
        mosaic=1.0,      # Sử dụng kỹ thuật mosaic (ghép 4 ảnh) với xác suất 100%
        mixup=0.1        # Sử dụng kỹ thuật mixup (trộn 2 ảnh và nhãn) với xác suất 10%
    )

    print("\nHoàn tất quá trình huấn luyện MÔ HÌNH MỚI.")
    print(f"Kết quả huấn luyện được lưu tại: runs/detect/{PROJECT_NAME}")
    print("Hãy vào thư mục trên, vào tiếp thư mục 'weights' và lấy file 'best.pt'.")
    print("Đổi tên file đó thành 'best_new.pt' và copy vào thư mục 'models'.")