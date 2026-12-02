import sys
import numpy as np                  # Thư viện tính toán ma trận
import pandas as pd                 # Thư viện đọc file CSV

sys.stdout.reconfigure(encoding='utf-8')  # Tránh lỗi hiển thị tiếng Việt trên Windows

# 1. TỰ CÀI ĐẶT THUẬT TOÁN MẠNG PERCEPTRON 1 NƠ-RON
class MangPerceptron:
    def __init__(self, trong_so_ban_dau=None, do_lech_ban_dau=0.0, so_vong_lap_toi_da=1000):
        self.trong_so_ban_dau = trong_so_ban_dau      # Trọng số W khởi tạo (nếu đề bài cho sẵn)
        self.do_lech_ban_dau = do_lech_ban_dau        # Độ lệch b khởi tạo
        self.so_vong_lap_toi_da = so_vong_lap_toi_da  # Giới hạn vòng lặp để tránh treo máy
        self.trong_so = None                          # Lưu trọng số W cuối cùng sau khi học
        self.do_lech = None                           # Lưu độ lệch b cuối cùng sau khi học
        self.so_vong_hoi_tu = 0                       # Đếm số vòng lặp (epoch) để mạng hội tụ

    def _ham_hardlim(self, n):
        return np.where(n >= 0, 1, 0) # Hàm bước nhảy cứng: >= 0 trả 1, < 0 trả 0

    def huan_luyen(self, X, y):
        X = np.array(X, dtype=float)                  # Ép X về mảng số thực
        y = np.array(y, dtype=float)                  # Ép nhãn y về mảng 1 chiều

        W = np.zeros(X.shape[1], dtype=float) if self.trong_so_ban_dau is None else np.array(self.trong_so_ban_dau, dtype=float).copy()
        b = float(self.do_lech_ban_dau)               # Khởi tạo độ lệch b

        for vong in range(1, self.so_vong_lap_toi_da + 1):  # Chạy qua từng vòng lặp (epoch)
            so_loi = 0                                # Đếm số mẫu bị dự đoán sai trong vòng này
            for i in range(len(X)):                   # Duyệt từng mẫu dữ liệu i
                tong_vao = np.dot(W, X[i]) + b        # Tính net = W * x_i + b
                dau_ra = self._ham_hardlim(tong_vao)  # Đưa qua hàm hardlim lấy đầu ra 0 hoặc 1
                sai_so = y[i] - dau_ra                # Tính sai số e = nhãn thật - đầu ra
                if sai_so != 0:                       # Nếu có sai số thì cập nhật ngay
                    W = W + sai_so * X[i]             # Cập nhật trọng số W
                    b = b + sai_so                    # Cập nhật độ lệch b
                    so_loi += 1                       # Tăng số lượng mẫu sai lên 1

            if so_loi == 0:                           # Nếu cả vòng không sai mẫu nào -> đã hội tụ
                self.so_vong_hoi_tu = vong            # Lưu số vòng lặp đã hội tụ
                break                                 # Kết thúc huấn luyện
        else:
            self.so_vong_hoi_tu = self.so_vong_lap_toi_da

        self.trong_so = W                             # Lưu trọng số W cuối cùng
        self.do_lech = b                              # Lưu độ lệch b cuối cùng
        return self

    def du_doan(self, X_moi):
        X_moi = np.array(X_moi, dtype=float)          # Ép mẫu mới về mảng số thực
        return self._ham_hardlim(np.dot(X_moi, self.trong_so) + self.do_lech) # Dự đoán nhãn 0/1

# 2. ĐỌC FILE CSV, HUẤN LUYỆN VÀ DỰ ĐOÁN
bang_3 = pd.read_csv('bai3_perceptron.csv')         # Đọc file dữ liệu phân loại quả
du_lieu_3 = bang_3.values           # Chuyển bảng sang mảng NumPy
X3 = du_lieu_3[:, :-1]              # Lấy 2 cột đầu (Cân nặng, Độ chín)
t3 = du_lieu_3[:, -1]               # Lấy cột cuối (Nhãn: 0 Xanh, 1 Chín)

mo_hinh_3 = MangPerceptron(trong_so_ban_dau=[0.0, 0.0], do_lech_ban_dau=0.0).huan_luyen(X3, t3)

print(f"Hội tụ sau: {mo_hinh_3.so_vong_hoi_tu} vòng lặp (epoch)")
print(f"Trọng số cuối W = {mo_hinh_3.trong_so}, Độ lệch b = {mo_hinh_3.do_lech}")

qua_moi = [[9, 2], [4, 7]]
nhan_3 = mo_hinh_3.du_doan(qua_moi)

for i in range(len(qua_moi)):
    ket_luan = "Chín" if nhan_3[i] == 1 else "Xanh"
    print(f"Quả {qua_moi[i]}: Nhãn {nhan_3[i]} ({ket_luan})")
