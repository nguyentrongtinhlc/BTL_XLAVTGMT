import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk, ImageDraw, ImageFont
from ultralytics import YOLO
import os

# --- CẤU HÌNH TOÀN CỤC ---
MODEL_PATH = 'runs/detect/traffic_sign_detection2/weights/best.pt'
FONT_PATH = 'VN/arial.ttf'
VIETNAMESE_NAMES_PATH = 'archive/class_names_vietnamese.txt'
CLASS_DESCRIPTIONS_PATH = 'archive/class_descriptions.txt'
FONT_SIZE = 16
CONFIDENCE_THRESHOLD = 0.4

# --- BẢNG MÀU & FONT ---
COLOR_BG = "#f0f0f0"
COLOR_FRAME = "#ffffff"
COLOR_TEXT = "#333333"
COLOR_BUTTON = "#db347c"
COLOR_BUTTON_HOVER = "#ea1313"
FONT_BOLD = ("Arial", 12, "bold")
FONT_NORMAL = ("Arial", 11)

# --- LỚP ỨNG DỤNG CHÍNH ---
class TrafficSignApp:
    def __init__(self, root):
        self.root = root
        # --- BIẾN MỚI CHO CHỨC NĂNG ZOOM ---
        self.image_with_boxes = None # Sẽ lưu ảnh gốc đã vẽ kết quả
        self.scale = 1.0 # Tỷ lệ phóng to ban đầu
        
        self.setup_main_window()
        self.load_resources()
        self.create_widgets()

    def setup_main_window(self):
        self.root.title("Hệ Thống Nhận Dạng Biển Báo Giao Thông Chuyên Nghiệp")
        self.root.geometry("1200x700")
        self.root.configure(bg=COLOR_BG)

    def load_resources(self):
        try:
            if not os.path.exists(MODEL_PATH): raise FileNotFoundError(f"Không tìm thấy mô hình: {MODEL_PATH}")
            self.model = YOLO(MODEL_PATH)
            self.vietnamese_names_map = self.load_data_from_file(VIETNAMESE_NAMES_PATH)
            self.class_descriptions_map = self.load_data_from_file(CLASS_DESCRIPTIONS_PATH)
        except Exception as e:
            messagebox.showerror("Lỗi Khởi Động", f"Không thể tải các file cần thiết: {e}")
            self.root.destroy()

    def create_widgets(self):
        # --- Cột bên trái ---
        left_frame = tk.Frame(self.root, width=350, bg=COLOR_FRAME, padx=15, pady=15)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, expand=False)
        left_frame.pack_propagate(False)

        self.btn_select = tk.Button(left_frame, text="Chọn Ảnh và Nhận Dạng", command=self.open_file_dialog, 
                                    font=FONT_BOLD, bg=COLOR_BUTTON, fg="white", relief=tk.FLAT, pady=10)
        self.btn_select.pack(pady=(0, 20), fill=tk.X)
        self.btn_select.bind("<Enter>", lambda e: self.btn_select.config(bg=COLOR_BUTTON_HOVER))
        self.btn_select.bind("<Leave>", lambda e: self.btn_select.config(bg=COLOR_BUTTON))

        tk.Label(left_frame, text="Thông Tin Chi Tiết", font=FONT_BOLD, bg=COLOR_FRAME, fg=COLOR_TEXT).pack(anchor=tk.W)

        self.description_text = scrolledtext.ScrolledText(left_frame, wrap=tk.WORD, font=FONT_NORMAL, 
                                                          bg="#fafafa", relief=tk.SUNKEN, bd=1)
        self.description_text.pack(fill=tk.BOTH, expand=True)
        self.description_text.insert(tk.END, "Vui lòng chọn một ảnh để bắt đầu...")
        self.description_text.config(state=tk.DISABLED)

        # --- Cột bên phải ---
        right_frame = tk.Frame(self.root, bg=COLOR_BG, padx=10, pady=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.image_label = tk.Label(right_frame, bg="#e0e0e0")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # --- GẮN SỰ KIỆN LĂN CHUỘT ---
        self.image_label.bind("<MouseWheel>", self.on_mouse_wheel) # Cho Windows & macOS
        self.image_label.bind("<Button-4>", self.on_mouse_wheel)   # Cho Linux (Scroll Up)
        self.image_label.bind("<Button-5>", self.on_mouse_wheel)   # Cho Linux (Scroll Down)

        self.status_label = tk.Label(self.root, text="Sẵn sàng", bd=1, relief=tk.SUNKEN, anchor=tk.W, padx=10)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def open_file_dialog(self):
        file_path = filedialog.askopenfilename(title="Chọn một file ảnh", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if file_path:
            self.process_and_display_image(file_path)

    def process_and_display_image(self, image_path):
        try:
            self.status_label.config(text="Đang xử lý...")
            self.root.update_idletasks()

            results = self.model.predict(source=image_path, conf=CONFIDENCE_THRESHOLD, verbose=False)
            result = results[0]
            
            image_pil = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image_pil)
            font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
            
            all_descriptions = ""
            detections = sorted(result.boxes, key=lambda x: x.conf[0], reverse=True)

            for i, box in enumerate(detections):
                # ... (Phần vẽ và lấy thông tin chú thích giữ nguyên) ...
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_code = self.model.names[class_id]
                display_name = self.vietnamese_names_map.get(class_code, class_code)
                description = self.class_descriptions_map.get(class_code, "Không có chú thích.")
                all_descriptions += f"{i+1}. {display_name} (Độ tin cậy: {confidence:.0%})\n   Ý nghĩa: {description}\n\n"
                label = f"{display_name} {confidence:.2f}"
                x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0]]
                draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
                bbox = draw.textbbox((x1, y1 - FONT_SIZE - 10), label, font=font)
                draw.rectangle(bbox, fill="lime")
                draw.text((bbox[0] + 2, bbox[1]), label, font=font, fill="black")

            # Lưu ảnh đã vẽ vào biến instance
            self.image_with_boxes = image_pil 
            
            # Tính toán tỷ lệ ban đầu để ảnh vừa với khung nhìn
            img_w, img_h = self.image_with_boxes.size
            frame_w = self.image_label.winfo_width()
            frame_h = self.image_label.winfo_height()
            self.scale = min(frame_w / img_w, frame_h / img_h)
            
            self.update_image_display() # Cập nhật hiển thị với tỷ lệ mới

            # Cập nhật văn bản chú thích
            self.description_text.config(state=tk.NORMAL)
            self.description_text.delete(1.0, tk.END)
            self.description_text.insert(tk.END, all_descriptions if all_descriptions else "Không nhận dạng được biển báo.")
            self.description_text.config(state=tk.DISABLED)

            self.status_label.config(text=f"Hoàn tất! Tìm thấy {len(detections)} biển báo.")
        except Exception as e:
            messagebox.showerror("Lỗi Xử Lý", f"Lỗi khi xử lý ảnh: {e}")
            self.status_label.config(text="Sẵn sàng")

    # --- HÀM MỚI CHO CHỨC NĂNG ZOOM ---
    def on_mouse_wheel(self, event):
        """Xử lý sự kiện lăn con lăn chuột để phóng to/thu nhỏ."""
        if self.image_with_boxes is None:
            return # Không làm gì nếu chưa có ảnh

        zoom_factor = 1.1 # Phóng to 10%
        # Xác định hướng lăn chuột
        if event.num == 5 or event.delta < 0: # Lăn xuống (thu nhỏ)
            self.scale /= zoom_factor
        if event.num == 4 or event.delta > 0: # Lăn lên (phóng to)
            self.scale *= zoom_factor
        
        # Giới hạn tỷ lệ phóng to/thu nhỏ
        self.scale = max(0.1, min(self.scale, 5.0))
        
        self.update_image_display()

    # --- HÀM MỚI ĐỂ CẬP NHẬT ẢNH ---
    def update_image_display(self):
        """Thay đổi kích thước và cập nhật ảnh trên giao diện."""
        if self.image_with_boxes is None:
            return

        # Lấy kích thước gốc của ảnh đã vẽ
        original_w, original_h = self.image_with_boxes.size
        
        # Tính kích thước mới dựa trên tỷ lệ scale
        new_width = int(original_w * self.scale)
        new_height = int(original_h * self.scale)

        # Thay đổi kích thước ảnh
        resized_image = self.image_with_boxes.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Chuyển sang định dạng Tkinter và hiển thị
        img_tk = ImageTk.PhotoImage(resized_image)
        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk

    def load_data_from_file(self, file_path):
        data_map = {}
        if not os.path.exists(file_path): return None
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line: parts = line.strip().split(':', 1); data_map[parts[0].strip()] = parts[1].strip()
        return data_map

# --- ĐIỂM BẮT ĐẦU CỦA CHƯƠNG TRÌNH ---
if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficSignApp(root)
    root.mainloop()