# Cải thiện SAINT+ từ bộ references

**Train trên Kaggle:** import `kaggle_saint_plus_v5.ipynb`, thêm dataset Riiid,
bật GPU rồi Run All. Notebook đã nhúng đủ mã nguồn và dùng cấu hình `RIIID_*`
giống bản v4. Xem `KAGGLE_V5.md` để biết đường dẫn, outputs và các biến cấu hình.

Notebook đã sửa sau khi đọc kết quả thực tế. Mặc định hiện dùng 15M dòng và user
split như v4. Ba profile `v4_control`, `v5_matched`, `v5_regularized` được mô tả
trong `KAGGLE_V5.md`. Các kết quả smoke test và thiết lập temporal bên dưới ghi lại
bản v5 ban đầu, cần xem cấu hình trong metadata của từng lần chạy.

## Kết luận từ các file thực tế

Có thể học cách biểu diễn lịch sử và tổ chức thí nghiệm của LSTM–SAKT để cải thiện
SAINT+. Không cần thay toàn bộ Transformer bằng mô hình khác. Bản v4 của dự án đã
có LSTM bên cạnh Transformer, attention theo thời gian và mặt nạ bundle.

Kiểm kê thực tế: **30 file, gồm 10 file `nn_` và 20 file thống kê**. Thư mục này
không có `.py`, `.ipynb`, checkpoint, target riêng, `row_id`, validation hay bảng
kết quả thí nghiệm. Vì vậy chưa xác minh được tác giả/top 2, script train, quy trình
lọc dữ liệu, công thức chuẩn hóa hoặc mức đóng góp AUC của từng feature. Tên file
không đủ để tái dựng các chi tiết đó.

`reference_inventory.csv` ghi shape, dtype, kích thước và trạng thái đọc của từng
file. Tạo lại bằng `python -X utf8 inspect_references.py`.

**Không ghép trực tiếp references vào train hiện tại.** Cùng 400.656 hàng không
chứng minh cùng thứ tự mẫu. Cần mã nguồn hoặc bảng ánh xạ tới câu hỏi đích/row_id,
nhãn, quy ước padding và thời điểm feature khả dụng. Một hàng lịch sử có 400 phần tử
cũng không chứng minh câu hỏi đích nằm trong hay ngoài cửa sổ đó.

## File nào dùng làm đầu vào chuỗi?

Cả 10 file dưới đây có shape `(400656, 400)`. Chúng là dữ liệu đã xử lý, không phải
script huấn luyện hoặc script lọc. Vai trò trong bảng dựa trên tên; cách dịch vị trí
và chuẩn hóa chính xác vẫn cần mã nguồn gốc.

| File (bỏ hậu tố `_train.npy`) | Vai trò dự kiến | Đối chiếu dự án |
| --- | --- | --- |
| `nn_content_id_history_length_400` | Lịch sử ID câu hỏi | v4 có `exercise_id`; v5 có `nn_content_id` |
| `nn_correctness_history_length_400` | Lịch sử đúng/sai | v4/v5 có, phải che cùng bundle |
| `nn_user_answer_history_length_400` | Lịch sử lựa chọn 0–3 | v5 bổ sung, chỉ đưa vào lịch sử đã dịch |
| `nn_normed_elapsed_history_length_400` | Thời gian làm câu trong lịch sử | v4/v5 có elapsed; không giả định cùng chuẩn hóa |
| `nn_normed_log_timestamp_history_length_400` | Thời gian tích lũy dạng log | Chưa có kênh tương đương hoàn toàn; v4/v5 có thời gian tương đối và `since_first` |
| `nn_normed_modified_timedelta_history_length_400` | Khoảng thời gian đã điều chỉnh | v4/v5 có lag và `lag_adj`; chưa biết công thức gốc |
| `nn_question_had_explanation_history_length_400` | Lịch sử xem giải thích | v4/v5 có |
| `nn_task_container_id_history_length_400` | Lịch sử container | Chưa đưa ID container vào embedding |
| `nn_task_container_id_diff_history_length_400` | Biến thiên container | Chưa có kênh trực tiếp |
| `nn_content_type_id_diff_history_length_400` | Biến thiên loại tương tác | Chưa có kênh trực tiếp; v4/v5 chỉ có tổng lecture |

Không nên tự động embedding mọi container ID: cần biết ý nghĩa và xử lý khi số ID
không tăng đơn điệu. Không suy ra phép biến đổi từ chữ `diff` trong tên file.

## Nhóm handcrafted / rolling

| File hoặc nhóm file | Shape | Có thể kết luận / cần kiểm chứng |
| --- | --- | --- |
| `rolling_mean_sum_count_train.npy` | `(400656, 2)` | Hai giá trị thống kê; cần mã nguồn để xác định thứ tự tổng/đếm |
| `rolling_mean_sum_count_for_part_train.npy` | `(400656, 7, 2)` | Theo 7 part; v4 có `part_acc` cho part hiện tại |
| `rolling_mean_sum_count_for_6_tags_and_whole_tag_train.npy` | `(400656, 189, 2)` | Theo 189 chiều tag/nhóm; không thể đồng nhất mọi chiều với tag gốc chỉ từ tên |
| `rolling_mean_sum_count_for_content_id_darkness_train.npy` | Chưa giải mã | Header là pickle tham chiếu SciPy sparse, không phải `.npy` chuẩn; không biết shape/công thức darkness |
| `n_samples_rolling_mean_train.npy` | `(400656, 200)` | Mảng int8 có `-1`; không phải 200 scalar mean đã tính sẵn |
| `norm_rolling_count_and_cut_for_user_answer_train.npy` | `(400656, 4)` | Thống kê lựa chọn 4 đáp án; v5 thêm tần suất lịch sử có làm mượt |
| `rolling_mean_for_prior_question_elapsed_time_train.npy` và `positive_…`, `negative_…` | Mỗi file `(400656, 3)` | Thống kê thời gian tổng thể và có điều kiện; chưa xác định ý nghĩa 3 cột |
| `rolling_mean_for_prior_question_had_explanation_train.npy` và `positive_…`, `negative_…` | Mỗi file `(400656, 3)` | Thống kê giải thích tổng thể và có điều kiện; chưa xác định ý nghĩa 3 cột |
| `rolling_sum_for_prior_question_isnull_train.npy` | `(400656,)` | Thống kê thiếu dữ liệu; v5 thêm hai cờ thiếu cho prior hiện tại |
| `lec_rolling_count_train.npy` | `(400656,)` | Lecture tổng; v4/v5 đã có |
| `lec_part_rolling_count_train.npy` | `(400656, 7)` | Lecture theo part; chưa có |
| `lec_tags_rolling_count_train.npy` | `(400656, 189)` | Lecture theo tag/nhóm; chưa có |
| `lec_type_of_rolling_count_train.npy` | `(400656, 4)` | Lecture theo loại; chưa có |
| `timestamp_diff_train.npy`, `task_container_id_diff_train.npy`, `content_type_id_diff_train.npy` | Mỗi file `(400656,)` | Các giá trị thời gian/chuyển trạng thái ngoài nhánh sequence |

Các file `_train` có thể là nguyên liệu cho neural network, một mô hình cây hoặc
blending. Không có script train nên chưa biết chính xác model nào sử dụng file nào.
Tương tự, không có bằng chứng về bộ lọc user, số hàng, lấy mẫu và cách chia tập gốc.

## Điểm mạnh và khoảng trống của mã hiện tại

| Phần | v4 hiện có | v5 đã triển khai |
| --- | --- | --- |
| Kiến trúc | Transformer lịch sử + tùy chọn LSTM + cross-attention | Giữ thiết kế, thêm embedding lựa chọn đáp án trong lịch sử |
| Chống lộ nhãn | Mặt nạ bundle và test thay đổi đúng/sai, elapsed, explanation | Thêm test lựa chọn đáp án, features, gradient và các cấu hình tắt nhánh |
| Thời gian attention | Timestamp key chưa dịch cùng lịch sử | Timestamp key dịch cùng các token lịch sử |
| Thống kê tag | Một tag đầu tiên cho rolling | Thêm tổng hợp từ tất cả tag duy nhất của câu hỏi |
| Số feature rolling | 11 cơ bản + 9 bổ sung = 20 | Thêm 11 = 31; tên lưu trong metadata |
| Validation | Chia user ngẫu nhiên | Mặc định user split để đối chiếu v4; `--split temporal` dùng phần cuối từng user |
| Cắt chuỗi | Chunk độc lập, mất ngữ cảnh đầu chunk | Cửa sổ chồng ngữ cảnh, không cắt target bundle, mỗi nhãn tính loss một lần |
| Độ khó câu hỏi | Fit từ toàn bộ train, có nhãn của chính dòng train | Train dùng thống kê từ các fold user khác; val dùng toàn train |
| So sánh thí nghiệm | Có bật/tắt LSTM, time attention; dự đoán thiếu row_id | Thêm bật/tắt answer, rolling, chọn nhóm rolling; lưu row_id, config, checkpoint và signature validation |

Tên mới theo quy ước bạn yêu cầu: `nn_*` là kênh chuỗi; `rolling_features` là ma trận
thống kê tính từ lịch sử, `difficulty` là thống kê item và `user_acc` là thống kê
user. Chúng vẫn thay đổi theo bước thời gian nhưng không thuộc nhóm đầu vào chuỗi
thô. `target`, `loss_mask`, `row_id`, `user_id` là nhãn và metadata.

11 feature mới: trung bình/min/độ lệch chuẩn accuracy trên đủ các tag, trung bình
log số lần gặp tag, tỷ lệ tag chưa gặp, 4 tần suất chọn đáp án và 2 cờ thiếu prior.
Tag trùng trong cùng câu chỉ được đếm một lần. Cập nhật thống kê sau khi cả bundle
hoàn tất; không dùng đáp án của câu đang dự đoán.

Tùy chọn chia temporal là **theo lịch sử từng user**, không phải lấy mốc timestamp
tuyệt đối trên toàn bộ user: timestamp Riiid là thời gian tương đối từ lúc user bắt
đầu. Val được đánh giá tuần tự: bundle val sau được dùng nhãn của bundle val trước,
giống trường hợp phản hồi đã được trả về. Đây không phải bài toán dự đoán một lần
toàn bộ tương lai không có phản hồi. `--split user` đo thêm khả năng khái quát sang
user chưa xuất hiện khi train.

Giữ dữ liệu validation khỏi item statistics, kể cả elapsed suy ra từ prior của
bundle tiếp theo. Thống kê train được cross-fit theo user, nhưng prior làm mượt user
accuracy vẫn là prior chung của train. Chưa phải pipeline tái tạo 100% đội top 2.

## Các file để chạy bản mới

| File | Chức năng |
| --- | --- |
| `preprocess_v5.py` | Đọc CSV, giữ lecture count trước khi bỏ lecture, xác nhận nhãn/answer hợp lệ, split bundle, fit item statistics, cắt cửa sổ và xuất NPZ |
| `features_v5.py` | 11 rolling features mới; dùng lại logic v3/v4 |
| `dataset_v5.py` | Đọc NPZ theo schema mới |
| `model_v5.py` | Mô hình kế thừa thành phần v4, thêm answer history và căn chỉnh thời gian |
| `train_v5.py` | Huấn luyện, early stopping theo AUC, lưu checkpoint/history/predictions |
| `compare_runs.py` | So sánh AUC/logloss và blend đều; từ chối tập val khác row_id/nhãn |
| `test_v5.py` | Kiểm chứng cách tính bằng lịch sử độc lập, chống rò rỉ và phủ target |

Các bản v3/v4 và references được giữ để bạn đối chiếu. Checkpoint cũ không tương
thích trực tiếp với v5 do schema/embedding thay đổi; v5 cần train riêng.

## Cách chạy và thí nghiệm nên làm

Chạy PowerShell từ thư mục dự án, dùng Python đã có numpy, pandas, torch, sklearn.
Trên Windows, `-X utf8` tránh lỗi console tiếng Việt.

```powershell
python -X utf8 -m unittest test_v5 -v
python -X utf8 preprocess_v5.py --data-dir . --nrows 1000000 --out artifacts/v5 --max-len 200 --target-len 100
```

Bắt đầu với cùng một bộ dữ liệu đã xử lý và cùng seed. Mỗi run cần `--out` mới;
trainer từ chối ghi đè một run đã có lịch sử/checkpoint.

```powershell
# Baseline trong pipeline v5: 20 rolling features, tắt LSTM và answer history.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/baseline --rolling-set v4 --no-lstm --no-answer
# Chỉ thêm LSTM.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/lstm --rolling-set v4 --no-answer
# Chỉ thêm answer history so với run LSTM.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/answer --rolling-set v4
# Thêm nhóm 11 rolling features mới.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/full --rolling-set v5
# Đo đóng góp time-aware attention.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/no_time --no-time-attn
# Đo cả nhóm thống kê: tắt rolling_features, difficulty và user_acc.
python -X utf8 train_v5.py --data artifacts/v5 --out runs/no_rolling --no-rolling
python -X utf8 compare_runs.py runs/baseline runs/lstm runs/answer runs/full runs/no_time runs/no_rolling
```

Baseline ở trên vẫn dùng preprocessing và chỉnh sửa thời gian của v5; không phải
kết quả tái chạy nguyên trạng v4. Để đo tác động preprocessing, cần đánh giá hai bản
trên cùng row_id của holdout; không so trực tiếp AUC từ hai cách split khác nhau.

Sau đó lặp lại cấu hình tốt trên ít nhất 3 seed. Chỉ tăng history từ 200 lên 400 khi
đã có baseline ổn định. Ví dụ:

```powershell
python -X utf8 preprocess_v5.py --data-dir . --nrows 1000000 --out artifacts/v5_len400 --max-len 400 --target-len 100
python -X utf8 train_v5.py --data artifacts/v5_len400 --out runs/len400
python -X utf8 compare_runs.py runs/full runs/len400
```

Giữ `nrows`, split, seed, target-len và hyperparameter giống nhau; train trên cùng
row_id. Attention tốn bộ nhớ gần bậc hai theo độ dài, nên 400 có thể cần giảm batch.
Không cần thêm mọi feature trước khi đo; số lượng nhiều hơn không bảo đảm AUC tốt.

Ưu tiên tiếp theo sau ablation: lecture theo part/tag/loại (cần `lectures.csv`, hiện
chưa có), thời gian/explanation có điều kiện đúng–sai với thời điểm cập nhật được
kiểm chứng, rồi mới xét mô hình cây và blend dự đoán. Với blend, xem thêm tương
quan/sai số giữa model và giữ một holdout cuối chưa dùng để chọn cấu hình.

## Giới hạn và kết quả kiểm chứng

Máy hiện tại dùng PyTorch CPU. Đã chạy preprocessing 10.000 dòng thật thành
7.725 target train và 2.038 target val; 4 test v5 đều qua. Các test feature v4,
no-leak v4 và online/offline hiện có cũng qua. Chạy một epoch mô hình nhỏ 16 chiều
chỉ nhằm kiểm tra forward/backward, checkpoint và xuất dự đoán. **Không xem AUC của
smoke test là kết quả chất lượng mô hình; chưa có bằng chứng v5 tăng AUC.**

Trainer chưa triển khai online inference cho schema v5; `OnlineStore` hiện tại chỉ
có 11 features cơ bản. Trên Kaggle, bản mới ghi cửa sổ thành các file `.npy` và train
đọc memory map; NPZ vẫn được hỗ trợ. Feature engineering còn nạp dữ liệu nguồn vào
RAM, chưa phải pipeline streaming cho toàn bộ 100M tương tác. `--nrows 0` đọc toàn bộ CSV nên chỉ
dùng khi đã tính đủ bộ nhớ. Dữ liệu prefix giới hạn số hàng cũng có thể thiên lệch
user; cần kiểm tra độ phủ trước khi báo cáo kết quả chính thức.

Chưa thực hiện thêm các điều kiện lọc user/độ dài vì chưa có bằng chứng về bộ lọc
của tác giả, và loại user ít tương tác có thể làm đánh giá dễ hơn một cách giả tạo.
Khi có notebook/GitHub gốc, nên kiểm tra lần lượt entrypoint train, bước chọn mẫu,
split, định nghĩa từng `nn_`, rolling update và bảng ablation thật của họ.
