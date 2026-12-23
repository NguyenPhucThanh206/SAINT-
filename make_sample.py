import pandas as pd

print("Đang trích xuất 2 triệu dòng đầu tiên từ train.csv...")
# Lệnh nrows giúp Pandas chỉ đọc đúng số dòng cần thiết rồi dừng, không ngốn RAM
df_chunk = pd.read_csv("train.csv", nrows=2000000)

df_chunk.to_csv("sample_train.csv", index=False)
print("Hoàn tất! File sample_train.csv mới (2 triệu dòng) đã sẵn sàng.")