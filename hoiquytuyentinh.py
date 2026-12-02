
import sys
import numpy as np                  # Thư viện tính toán ma trận
import pandas as pd                 # Thư viện đọc file CSV

sys.stdout.reconfigure(encoding='utf-8')  # Tránh lỗi hiển thị tiếng Việt trên Windows

# 1. TỰ CÀI ĐẶT THUẬT TOÁN HỒI QUY TUYẾN TÍNH
class HoiQuyTuyenTinh:
    def __init__(self):
        self.trong_so = None        # Lưu các hệ số w1, w2, ...
        self.do_lech = None         # Lưu hệ số tự do w0 (bias)

    def huan_luyen(self, X, y):
        X = np.array(X, dtype=float)                # Ép X về mảng số thực
        y = np.array(y, dtype=float).reshape(-1, 1) # Ép y về dạng vector cột (N, 1)

        so_mau = X.shape[0]                         # Lấy số dòng dữ liệu (N)
        X_mo_rong = np.hstack((np.ones((so_mau, 1)), X))  # Thêm cột số 1 vào đầu X (Bias trick)

        A = np.dot(X_mo_rong.T, X_mo_rong)          # Tính ma trận A = X_mo_rong^T * X_mo_rong
        b = np.dot(X_mo_rong.T, y)                  # Tính vector b = X_mo_rong^T * y
        w = np.dot(np.linalg.pinv(A), b)            # Tìm nghiệm tối ưu w = giả nghịch đảo(A) * b

        self.do_lech = w[0, 0]                      # Lấy phần tử đầu làm độ lệch w0
        self.trong_so = w[1:].flatten()             # Lấy các phần tử sau làm mảng [w1, w2...]
        return self                                 # Trả về mô hình đã huấn luyện xong

    def du_doan(self, X_moi):
        X_moi = np.array(X_moi, dtype=float)        # Ép mẫu mới về mảng số thực
        return np.dot(X_moi, self.trong_so) + self.do_lech  # Tính y_du_doan = X_moi * w + w0

# 2. ĐỌC FILE CSV, HUẤN LUYỆN VÀ DỰ ĐOÁN
bang_1 = pd.read_csv('bai1_hoi_quy_tuyen_tinh.csv') # Đọc bảng dữ liệu từ file CSV
du_lieu_1 = bang_1.values           # Chuyển bảng sang mảng NumPy để tính toán
X1 = du_lieu_1[:, :-1]              # Lấy các cột đầu làm đầu vào X (Diện tích, Số phòng ngủ)
y1 = du_lieu_1[:, -1]               # Lấy cột cuối làm đầu ra y (Giá nhà)

mo_hinh_1 = HoiQuyTuyenTinh().huan_luyen(X1, y1)    # Tạo mô hình và chạy huấn luyện

print(f"Độ lệch (w0) = {mo_hinh_1.do_lech:.4f}")
print(f"Trọng số (w1, w2) = {np.round(mo_hinh_1.trong_so, 4)}")

gia_du_doan = mo_hinh_1.du_doan([[68, 3]])[0]       # Dự đoán giá nhà rộng 68 m2, 3 phòng ngủ
print(f"Dự đoán giá nhà [68m2, 3 PN]: {gia_du_doan:.4f} triệu VNĐ")


