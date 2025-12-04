# BÀI TẬP LỚN: XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH
## Đề tài: Xây dựng hệ thống nhận dạng biển báo giao thông Việt Nam bằng YOLOv8

Đây là dự án xây dựng một ứng dụng Desktop sử dụng mô hình AI YOLOv8 để nhận dạng biển báo giao thông tại Việt Nam. Ứng dụng có giao diện hiện đại, cho phép so sánh trực quan hiệu năng giữa một mô hình AI cơ bản và một mô hình đã được cải tiến thông qua việc bổ sung dữ liệu và áp dụng các kỹ thuật tăng cường dữ liệu.

### Thành viên nhóm
*   Nguyễn Trọng Tình - 20222389
*   Trần Hải An - 20220886

### Các công nghệ sử dụng
- **Ngôn ngữ:** Python
- **Mô hình AI:** YOLOv8 (từ thư viện `ultralytics`)
- **Giao diện người dùng (GUI):** CustomTkinter
- **Xử lý ảnh:** OpenCV, Pillow (PIL), NumPy

### Hướng dẫn cài đặt và sử dụng

**1. Clone repository về máy:**
```bash
git clone https://github.com/nguyentrongtinhlc/BTL_XLAVTGMT.git
cd BTL_XLAVTGMT
**2. Tải các file mô hình (.pt)
Do các file model có dung lượng lớn, chúng không được lưu trực tiếp trên GitHub. Vui lòng tải về từ các link Google Drive sau và đặt chúng vào thư mục models/: 
Mô hình CŨ: best_old.pt - [https://drive.google.com/file/d/17jbx440YtQKQMh_JpYep5lSNmc6fha7t/view?usp=drive_link]
Mô hình MỚI: best_new.pt - [https://drive.google.com/file/d/11TAGwNquelSnwdtQs2CDQsawi5uiglrZ/view?usp=drive_link]
**3. Tạo môi trường ảo và cài đặt các thư viện cần thiết
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường (trên Windows)
.\venv\Scripts\activate

# Cài đặt tất cả các thư viện từ file requirements.txt
pip install -r requirements.txt