import sys
import numpy as np                  # Thư viện tính toán ma trận
import pandas as pd                 # Thư viện đọc file CSV

sys.stdout.reconfigure(encoding='utf-8')  # Tránh lỗi hiển thị tiếng Việt trên Windows

# 1. TỰ CÀI ĐẶT THUẬT TOÁN HỒI QUY LOGISTIC
class HoiQuyLogistic:
    def __init__(self, toc_do_hoc=0.1, so_vong_lap=10000):
        self.toc_do_hoc = toc_do_hoc    # Hệ số học alpha
        self.so_vong_lap = so_vong_lap  # Tổng số bước lặp Gradient Descent
        self.trong_so = None            # Lưu các hệ số w1, w2, ...
        self.do_lech = None             # Lưu hệ số tự do w0 (bias)

    def _ham_sigmoid(self, z):
        return 1 / (1 + np.exp(-z))     # Chuyển giá trị z về xác suất trong khoảng (0, 1)

    def huan_luyen(self, X, y):
        X = np.array(X, dtype=float)                # Ép X về mảng số thực
        y = np.array(y, dtype=float).reshape(-1, 1) # Ép y về vector cột (N, 1)

        so_mau = X.shape[0]                         # Lấy số dòng dữ liệu (N)
        X_mo_rong = np.hstack((np.ones((so_mau, 1)), X))  # Thêm cột số 1 vào đầu X (Bias trick)
        w = np.zeros((X_mo_rong.shape[1], 1))       # Khởi tạo toàn bộ trọng số ban đầu bằng 0

        for _ in range(self.so_vong_lap):           # Lặp Gradient Descent
            y_du_doan = self._ham_sigmoid(np.dot(X_mo_rong, w))           # Tính xác suất dự đoán
            dao_ham = (1 / so_mau) * np.dot(X_mo_rong.T, (y_du_doan - y)) # Tính đạo hàm hàm mất mát
            w = w - self.toc_do_hoc * dao_ham                             # Cập nhật trọng số w

        self.do_lech = w[0, 0]                      # Tách phần tử đầu làm độ lệch w0
        self.trong_so = w[1:].flatten()             # Tách các phần tử sau làm [w1, w2...]
        return self

    def du_doan_xac_suat(self, X_moi):
        X_moi = np.array(X_moi, dtype=float)        # Ép mẫu mới về mảng số thực
        z = np.dot(X_moi, self.trong_so) + self.do_lech  # Tính tổng tuyến tính z
        return self._ham_sigmoid(z)                 # Trả về xác suất thuộc lớp 1

    def du_doan(self, X_moi, nguong=0.5):
        xac_suat = self.du_doan_xac_suat(X_moi)     # Tính xác suất dự đoán
        return np.where(xac_suat >= nguong, 1, 0)   # Nếu >= ngưỡng trả lớp 1, ngược lại lớp 0

# 2. ĐỌC FILE CSV, HUẤN LUYỆN VÀ DỰ ĐOÁN
bang_2 = pd.read_csv('bai2_hoi_quy_logistic.csv')   # Đọc file dữ liệu xét duyệt cho vay
du_lieu_2 = bang_2.values           # Chuyển bảng sang mảng NumPy
X2 = du_lieu_2[:, :-1]              # Lấy 2 cột đầu (Mức lương, Kinh nghiệm)
y2 = du_lieu_2[:, -1]               # Lấy cột cuối (Cho vay: 0 hoặc 1)

mo_hinh_2 = HoiQuyLogistic(toc_do_hoc=0.1, so_vong_lap=10000).huan_luyen(X2, y2)

print(f"Độ lệch (w0) = {mo_hinh_2.do_lech:.4f}")
print(f"Trọng số (w1, w2) = {np.round(mo_hinh_2.trong_so, 4)}")

ho_so_moi = [[7.5, 1.2], [5.5, 0.4]]
xac_suat_2 = mo_hinh_2.du_doan_xac_suat(ho_so_moi)  # Lấy xác suất
nhan_2 = mo_hinh_2.du_doan(ho_so_moi, nguong=0.5)   # Lấy nhãn phân loại 0/1

for i in range(len(ho_so_moi)):
    ket_luan = "Cho vay" if nhan_2[i] == 1 else "Từ chối"
    print(f"Hồ sơ {ho_so_moi[i]}: Xác suất = {xac_suat_2[i]:.4f} -> Nhãn: {nhan_2[i]} ({ket_luan})")
