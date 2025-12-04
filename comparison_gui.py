# Cần cài đặt thư viện giao diện hiện đại: pip install customtkinter
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont, ImageFilter, ImageEnhance # <-- Thêm ImageEnhance
from ultralytics import YOLO
import os
import numpy as np

# --- CẤU HÌNH TOÀN CỤC ---
MODEL_OLD_PATH = 'models/best_old.pt' 
MODEL_NEW_PATH = 'models/best_new.pt'
FONT_PATH = 'VN/arial.ttf' 
VIETNAMESE_NAMES_PATH = 'archive/class_names_vietnamese.txt'
CLASS_DESCRIPTIONS_PATH = 'archive/class_descriptions.txt'
IDEAL_IMAGES_PATH = 'ideal_images'
CONFIDENCE_THRESHOLD = 0.25

# --- CÀI ĐẶT GIAO DIỆN ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# --- LỚP CỬA SỔ XEM ẢNH ---
# Lớp ImageViewer (Phiên bản "Phòng Thí Nghiệm")
class ImageViewer(ctk.CTkToplevel):
    def __init__(self, master, pil_image):
        super().__init__(master)
        self.title("Phòng Thí Nghiệm Xử Lý Ảnh")
        self.geometry("1200x850")
        
        self.transient(master)
        self.focus_set()
        self.grab_set()
        
        self.original_pil_image = pil_image.copy()
        self.processed_image = pil_image.copy()

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.label = ctk.CTkLabel(self, text="")
        self.label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Frame điều khiển chứa tất cả các thanh trượt
        control_frame = ctk.CTkFrame(self)
        control_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(5, 10))
        control_frame.grid_columnconfigure(1, weight=1)

        # Thanh trượt Độ sáng
        ctk.CTkLabel(control_frame, text="Độ sáng:").grid(row=0, column=0, sticky="w", padx=(20, 10))
        self.brightness_slider = ctk.CTkSlider(control_frame, from_=-100, to=100, number_of_steps=200, command=self.apply_all_filters)
        self.brightness_slider.grid(row=0, column=1, sticky="ew", padx=(0, 20), pady=5)
        self.brightness_slider.set(0)

        # Thanh trượt Độ tương phản
        ctk.CTkLabel(control_frame, text="Tương phản:").grid(row=1, column=0, sticky="w", padx=(20, 10))
        self.contrast_slider = ctk.CTkSlider(control_frame, from_=0, to=4, number_of_steps=100, command=self.apply_all_filters)
        self.contrast_slider.grid(row=1, column=1, sticky="ew", padx=(0, 20), pady=5)
        self.contrast_slider.set(1) # 1 là giá trị gốc

        # Thanh trượt Gamma
        ctk.CTkLabel(control_frame, text="Gamma:").grid(row=2, column=0, sticky="w", padx=(20, 10))
        self.gamma_slider = ctk.CTkSlider(control_frame, from_=0.2, to=3.0, number_of_steps=100, command=self.apply_all_filters)
        self.gamma_slider.grid(row=2, column=1, sticky="ew", padx=(0, 20), pady=5)
        self.gamma_slider.set(1) # 1 là giá trị gốc

        # Thanh trượt Làm nét
        ctk.CTkLabel(control_frame, text="Làm nét:").grid(row=3, column=0, sticky="w", padx=(20, 10))
        self.sharpen_slider = ctk.CTkSlider(control_frame, from_=0, to=200, command=self.apply_all_filters)
        self.sharpen_slider.grid(row=3, column=1, sticky="ew", padx=(0, 20), pady=5)
        self.sharpen_slider.set(0)
        
        # Nút Reset
        reset_button = ctk.CTkButton(control_frame, text="Reset", command=self.reset_filters, width=80)
        reset_button.grid(row=0, column=2, rowspan=4, padx=20)

        self.bind("<Configure>", self.on_resize)
        self.after(100, self.on_resize)

    def apply_all_filters(self, _=None):
        """Áp dụng tất cả các bộ lọc theo thứ tự từ ảnh gốc."""
        temp_image = self.original_pil_image.copy()
        
        # 1. Độ sáng
        brightness_val = self.brightness_slider.get()
        enhancer = ImageEnhance.Brightness(temp_image)
        temp_image = enhancer.enhance(1 + brightness_val / 100.0)

        # 2. Độ tương phản
        contrast_val = self.contrast_slider.get()
        enhancer = ImageEnhance.Contrast(temp_image)
        temp_image = enhancer.enhance(contrast_val)

        # 3. Hiệu chỉnh Gamma
        gamma_val = self.gamma_slider.get()
        # Chuyển đổi thủ công vì Pillow không có sẵn hàm gamma
        temp_image = temp_image.point(lambda p: p ** (1.0 / gamma_val))
        
        # 4. Làm nét
        sharpness_percent = int(self.sharpen_slider.get())
        if sharpness_percent >= 5:
            temp_image = temp_image.filter(
                ImageFilter.UnsharpMask(radius=2, percent=sharpness_percent, threshold=3)
            )

        self.processed_image = temp_image
        self.on_resize()
    
    def reset_filters(self):
        """Đặt lại tất cả các thanh trượt về giá trị mặc định."""
        self.brightness_slider.set(0)
        self.contrast_slider.set(1)
        self.gamma_slider.set(1)
        self.sharpen_slider.set(0)
        self.apply_all_filters()

    def on_resize(self, event=None):
        """Hiển thị ảnh đã xử lý vừa với cửa sổ."""
        canvas_width = self.label.winfo_width()
        canvas_height = self.label.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1: return

        img_width, img_height = self.processed_image.size
        scale = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        ctk_image = ctk.CTkImage(self.processed_image, size=(new_width, new_height))
        self.label.configure(image=ctk_image)

# --- LỚP ỨNG DỤNG CHÍNH ---
class ComparisonApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Công Cụ So Sánh Hiệu Năng Mô Hình Nhận Dạng Biển Báo")
        self.geometry("1600x900")

        self.class_descriptions_map = None
        self.load_resources()
        self.setup_ui()

    def load_resources(self):
        self.status("Đang tải tài nguyên...")
        self.model_old = YOLO(MODEL_OLD_PATH)
        self.model_new = YOLO(MODEL_NEW_PATH)
        self.vietnamese_names_map = self._load_map_from_file(VIETNAMESE_NAMES_PATH)
        self.class_descriptions_map = self._load_map_from_file(CLASS_DESCRIPTIONS_PATH)
        self.status("Sẵn sàng!")
        
    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        top_frame = ctk.CTkFrame(self)
        top_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        top_frame.grid_columnconfigure((0, 1), weight=1)
        
        bottom_frame = ctk.CTkFrame(self)
        bottom_frame.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="nsew")
        bottom_frame.grid_columnconfigure((0, 1), weight=1)
        bottom_frame.grid_rowconfigure(1, weight=1)
        
        # --- Hiển thị ảnh ---
        ctk.CTkLabel(top_frame, text="Ảnh của mô hình cũ", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, pady=(0, 5))
        self.image_label_old = ctk.CTkLabel(top_frame, text="", fg_color="gray20")
        self.image_label_old.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
        self.confidence_label_old = ctk.CTkLabel(top_frame, text="Độ tin cậy: N/A")
        self.confidence_label_old.grid(row=2, column=0, pady=5)
        self.image_label_old.bind("<Button-1>", lambda e: self.open_image_viewer('old'))

        ctk.CTkLabel(top_frame, text="Ảnh của mô hình mới", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=1, pady=(0, 5))
        self.image_label_new = ctk.CTkLabel(top_frame, text="", fg_color="gray20")
        self.image_label_new.grid(row=1, column=1, sticky="nsew", padx=(5, 0))
        self.confidence_label_new = ctk.CTkLabel(top_frame, text="Độ tin cậy: N/A")
        self.confidence_label_new.grid(row=2, column=1, pady=5)
        self.image_label_new.bind("<Button-1>", lambda e: self.open_image_viewer('new'))

        # --- Chú thích 2 cột ---
        ctk.CTkLabel(bottom_frame, text="--- MÔ HÌNH CŨ ---", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, pady=(5,0))
        self.desc_scroll_frame_old = ctk.CTkScrollableFrame(bottom_frame, label_text="")
        self.desc_scroll_frame_old.grid(row=1, column=0, sticky="nsew", padx=(0,5))
        
        ctk.CTkLabel(bottom_frame, text="--- MÔ HÌNH MỚI ---", font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=1, pady=(5,0))
        self.desc_scroll_frame_new = ctk.CTkScrollableFrame(bottom_frame, label_text="")
        self.desc_scroll_frame_new.grid(row=1, column=1, sticky="nsew", padx=(5,0))
        
        self.btn_select = ctk.CTkButton(self, text="Chọn ảnh", command=self.process_image, height=40, font=ctk.CTkFont(size=14, weight="bold"))
        self.btn_select.grid(row=2, column=0, columnspan=2, padx=10, pady=10)
        
        # Biến lưu trữ ảnh
        self.processed_image_old = None
        self.processed_image_new = None
        self.original_image = None

    def process_image(self):
        file_path = filedialog.askopenfilename(title="Chọn một file ảnh", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if not file_path: return

        try:
            self.status("Đang xử lý...")
            
            # Tải và lưu ảnh gốc
            self.original_image = Image.open(file_path).convert("RGB")
            
            # Tạo bản sao để vẽ lên
            image_to_process_old = self.original_image.copy()
            image_to_process_new = self.original_image.copy()

            self.processed_image_old, conf_old, detections_old = self._run_inference(self.model_old, image_to_process_old, "red")
            self._update_display(self.image_label_old, self.confidence_label_old, self.processed_image_old, conf_old)
            
            self.processed_image_new, conf_new, detections_new = self._run_inference(self.model_new, image_to_process_new, "#00FF00")
            self._update_display(self.image_label_new, self.confidence_label_new, self.processed_image_new, conf_new)
            
            self.update_description_area(detections_old, self.desc_scroll_frame_old)
            self.update_description_area(detections_new, self.desc_scroll_frame_new)
            self.status("Hoàn tất!")
        except Exception as e:
            messagebox.showerror("Lỗi Xử Lý", f"Lỗi: {e}")
            self.status("Lỗi!")

    def _run_inference(self, model, image_pil, box_color):
        results = model.predict(source=image_pil, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
        
        draw = ImageDraw.Draw(image_pil)
        font_label = ImageFont.truetype(FONT_PATH, 14)
        detections = []
        confidences = []
        
        for box in results.boxes:
            conf = float(box.conf[0])
            confidences.append(conf)
            class_id = int(box.cls[0])
            class_code = model.names[class_id]
            
            detections.append({'code': class_code, 'conf': conf})
            
            x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0]]
            label = f"{class_code} {conf:.2f}"
            
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
            text_bbox = draw.textbbox((x1, y1), label, font=font_label)
            text_height = text_bbox[3] - text_bbox[1]
            text_width = text_bbox[2] - text_bbox[0]
            
            draw.rectangle((x1, y1 - text_height - 4, x1 + text_width + 4, y1), fill=box_color)
            draw.text((x1 + 2, y1 - text_height - 2), label, font=font_label, fill="black")
            
        avg_confidence = np.mean(confidences) if confidences else 0
        return image_pil, avg_confidence, detections

    def update_description_area(self, detections, scroll_frame):
        for widget in scroll_frame.winfo_children():
            widget.destroy()
        if not detections:
            ctk.CTkLabel(scroll_frame, text="Không nhận dạng được biển báo.").pack(anchor="w", padx=10)
        else:
            sorted_detections = sorted(detections, key=lambda x: x['conf'], reverse=True)
            for det in sorted_detections:
                self.create_desc_entry(scroll_frame, det['code'], det['conf'])

    def create_desc_entry(self, parent_frame, code, conf):
        entry_frame = ctk.CTkFrame(parent_frame, fg_color="transparent")
        entry_frame.pack(fill="x", pady=4, padx=5)
        
        ideal_img_path = os.path.join(IDEAL_IMAGES_PATH, f"{code}.png")
        if not os.path.exists(ideal_img_path):
             ideal_img_path = os.path.join(IDEAL_IMAGES_PATH, f"{code}.jpg")
        
        img_label_container = ctk.CTkFrame(entry_frame, fg_color="transparent", width=60)
        img_label_container.pack(side="left", padx=(0, 10))
        if os.path.exists(ideal_img_path):
            ideal_img_pil = Image.open(ideal_img_path)
            ideal_img_tk = ctk.CTkImage(ideal_img_pil, size=(50, 50))
            img_label = ctk.CTkLabel(img_label_container, image=ideal_img_tk, text="")
            img_label.pack()

        full_name = self.vietnamese_names_map.get(code, "Không rõ tên")
        description = self.class_descriptions_map.get(code, "Không có mô tả chi tiết.")
        
        desc_text = f"{code}: {full_name}\n"
        desc_text += f"Độ tin cậy: {conf:.0%}\n"
        desc_text += f"Ý nghĩa: {description}"
        
        text_label = ctk.CTkLabel(entry_frame, text=desc_text, justify="left", wraplength=600)
        text_label.pack(side="left", anchor="w", fill="x", expand=True)

    def _update_display(self, image_label, conf_label, pil_image, confidence):
        canvas_width = 750 
        canvas_height = 500
        img_w, img_h = pil_image.size
        scale = min(canvas_width / img_w, canvas_height / img_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        ctk_image = ctk.CTkImage(pil_image, size=(new_w, new_h))
        image_label.configure(image=ctk_image)
        conf_label.configure(text=f"Độ tin cậy (trung bình): {confidence:.2%}" if confidence > 0 else "Độ tin cậy: N/A")

    def _load_map_from_file(self, file_path):
        data_map = {}
        if not os.path.exists(file_path): 
            print(f"Cảnh báo: Không tìm thấy file {file_path}")
            return data_map
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line:
                    parts = line.strip().split(':', 1)
                    if len(parts) == 2:
                        data_map[parts[0].strip()] = parts[1].strip()
        return data_map
    
    def open_image_viewer(self, image_type):
        # Vì cả hai đều chung một ảnh gốc, ta chỉ cần mở self.original_image
        if self.original_image:
            ImageViewer(self, self.original_image)

    def status(self, message):
        print(message)

if __name__ == "__main__":
    app = ComparisonApp()
    app.mainloop()