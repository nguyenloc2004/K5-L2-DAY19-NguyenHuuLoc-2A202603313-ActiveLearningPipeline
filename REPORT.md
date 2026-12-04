# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số pretrain trên COCO). Mọi vòng train dùng cùng một cấu hình: 50 epoch, `imgsz=640`, `freeze=23`, `batch=8`, optimizer AdamW, `lr0=0,001`, `seed=19`. Với `freeze=23`, backbone và neck được giữ nguyên, chỉ lớp Detect cuối cùng được cập nhật.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, lấy từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng cộng 93 box: `car` 78, `truck` 6, `pedestrian` 9. Bộ test lệch lớp mạnh: car chiếm khoảng 84% số box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: tôi chạy `init --seed 42` và giữ nguyên danh sách tool gợi ý. 20 ảnh được chia đều cho 7 đoạn ghi của pool: 3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh từ R10. Sau khi gán nhãn có 43 box (31 car, 6 truck, 6 pedestrian), trong đó 4 ảnh không có box nào.
  Lý do giữ cách chọn này:
  1. Trải đều mọi đoạn ghi để ngay từ đầu model thấy đủ các loại cảnh trong pool, không bị lệch về một vài cảnh.
  2. Chọn ngẫu nhiên với seed cố định, không dựa vào model, nên vòng 0 là mốc công bằng để so với các vòng do model chọn.
  3. Giữ lại 4 ảnh không có vật làm mẫu nền, giúp model học được chỗ nào *không* có xe hay người và bớt nhận nhầm.
- **Quy ước tôi tự thêm khi gán nhãn**:
  - Xe có thùng lồng cao, nhìn từ phía sau: gán `truck` (ảnh `d19_191`, round1). Cùng loại xe ở `d19_230` được model gợi ý `car`, tôi đổi sang `truck` để nhất quán.
  - Xe bị cắt ở mép ảnh, chỉ thấy một phần thân và không rõ thùng hàng: gán `car` (ảnh `d19_093`, round1: tôi đổi box ở mép trái từ `truck` model gợi ý sang `car`).
  - Ảnh chỉ có xe rất xa, thấp dưới 16 px: duyệt với 0 box (`d19_048`, `d19_061`, round2). Pre-label có box dưới ngưỡng (tô cam) thì tôi xóa, còn box đủ cao nhưng vẽ lệch thì tôi kéo lại cho sát.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.653 | 0.776 | 0.817 | 0.796 | 0.881 | 0.254 | 0.823 |
| round0 | 20 | 0.782 | 0.868 | 0.849 | 0.859 | 0.945 | 0.509 | 0.892 |
| round1 | 35 | 0.807 | 0.842 | 0.860 | 0.851 | 0.949 | 0.585 | 0.889 |
| round2 | 50 | 0.819 | 0.863 | 0.882 | 0.872 | 0.945 | 0.568 | 0.944 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 56 / 4 / 1 / 9 / 3 | `d19_191` (độ bất định 0,927; 6 box có conf ≥ 0,05), `d19_097` (0,899; 6), `d19_239` (0,868; 6). Cả ba đều là ảnh có nhiều vật thể. `d19_191`: xe thùng lồng tối màu ở giữa đường là ca giữa car và truck, và các xe xa ở ngã tư rất nhỏ. `d19_097`: ngược sáng lúc hoàng hôn, xe ở bóng tối và xe đỗ bị cắt ở hai mép ảnh. `d19_239`: người đi bộ bị cắt ở mép phải, xe tải trắng bị xe con che một phần, và xe đỗ xa ở bên trái. |
| round2 | 15/15 | 29 / 4 / 1 / 7 / 4 | `d19_012` (0,874; 7 box): ngược sáng mạnh vì mặt trời ở phía trước, và dãy xe đỗ chồng lên nhau ở lề trái nên khó tách từng xe. `d19_048` và `d19_061` (0,500; 0 box): model không đưa ra box nào ở conf ≥ 0,05, nên ảnh nhận điểm mặc định 0,5 theo quy tắc "ảnh không có box nhận điểm 0,5" trong README. Điểm này không phản ánh sự phân vân giữa các box mà phản ánh việc model không thấy gì. Khi soát, cả hai ảnh là đường vắng, chỉ có xe ở rất xa thấp dưới 16 px. Vì vậy tôi duyệt cả hai với 0 box: model không bỏ sót vật nào đạt tiêu chí, và hai ảnh này chiếm 2 suất chọn mà không thêm box nào. |

Cả hai vòng đều đã duyệt hết 15/15 ảnh.

Nhận xét từ số box:

- **Round1**: model đưa ra 64 box (56 + 4 + 1 + 3). Tôi giữ nguyên 56 box (87,5%), phải sửa 8 box (12,5%) và thêm 9 box mà model bỏ sót. Sau khi duyệt có 70 box.
- **Round2**: model đưa ra 38 box. Tôi giữ nguyên 29 box (76%), phải sửa 9 box (khoảng 24%) và thêm 7 box. Sau khi duyệt có 41 box.
- Tỷ lệ box phải sửa tăng gần gấp đôi ở round2. Có thể ảnh round2 khó hơn với model hiện tại. Mỗi vòng chỉ có 1 box đổi lớp, nên phần lớn công sức duyệt dành cho việc chỉnh khung và thêm vật bị bỏ sót, không phải sửa nhầm lớp.

Tôi chưa duyệt vòng 3 nên bảng không có dòng round3.

## 4. Phân tích

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

- **So sánh model sau train với baseline COCO** (AP50):

  | Lớp | Baseline COCO | Round2 | Thay đổi |
  |---|---:|---:|---:|
  | car | 0,881 | 0,945 | +0,064 |
  | truck | 0,254 | 0,568 | +0,314 |
  | pedestrian | 0,823 | 0,944 | +0,121 |
  | **mAP50** | **0,653** | **0,819** | **+0,166** |

  Cả ba lớp đều tăng. Riêng car, gần như toàn bộ mức tăng đến từ vòng 0: AP50 car đạt 0,945 ngay sau round0, rồi đứng yên ở 0,949 (round1) và 0,945 (round2). Chênh lệch ±0,004 nằm trong mức nhiễu của một lần train.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Truck** tăng nhiều nhất (+0,314) nhưng vẫn kém nhất (0,568). Ở ngưỡng 0,25, số nhận nhầm truck giảm từ 11 xuống 3, còn số đúng giảm từ 4 xuống 3 trên 6 truck. Tức precision tăng từ khoảng 0,27 lên 0,50, còn recall giảm từ 0,67 xuống 0,50. AP truck tăng chủ yếu vì model bớt gọi nhầm truck, chứ không phải vì tìm được thêm truck.
  - Giả thuyết vì sao truck kém:
    1. Ít mẫu: round0 chỉ có 6 box truck, round1 thêm 6 và round2 thêm 5, tổng 17 box truck so với 123 box car.
    2. Ranh giới car và truck mơ hồ (pickup, van, xe thùng nhỏ), và quy ước truck của bộ dữ liệu này có thể khác định nghĩa truck của COCO. Đó cũng là một lý do khiến baseline nhận nhầm 11 box.
    3. Backbone bị đóng băng (`freeze=23`), nên model chỉ học lại head trên đặc trưng của COCO và khó học thêm chi tiết để tách truck khỏi car.
    4. Test chỉ có 6 truck, nên con số 0,568 dao động mạnh theo từng box.
  - **Pedestrian** tăng +0,121 lên 0,944, dù qua ba vòng chỉ có 14 box pedestrian được thêm vào (6 + 5 + 3). Lớp person của COCO vốn đã mạnh, nên fine-tune chủ yếu giúp model quen với góc camera và kích thước người trong bộ dữ liệu này.
  - **Car** cải thiện ít nhất sau vòng 0 vì đã bão hòa: car có nhiều dữ liệu nhất, nên 20 ảnh đầu đã đủ để head thích nghi với miền ảnh mới.

- **Lỗi theo ID ảnh** (model round2):
  - **Bỏ sót (FN)**: `d19_266`, có 2 pedestrian cao 44 px và 41 px không được phát hiện ở ngưỡng 0,25. Giả thuyết: người nhỏ, trong khi tập train có rất ít pedestrian nhỏ (tổng 14 box pedestrian, round2 chỉ thêm 3), và backbone đóng băng nên khó học đặc trưng mới cho vật nhỏ. Trên ảnh, cả 4 người đứng sát nhau quanh cốp một chiếc xe đỗ. Model tìm được 2 người đứng thẳng ở bên phải (conf 0,62 và 0,40). Hai người bị bỏ sót gồm một người cúi vào cốp xe và chồng lên box car (x 278–301), và một người hẹp, khoảng 10 px, bị người khác và xe che phần lớn (x 311–321). Vậy giả thuyết thêm là tư thế cúi, bị che, và nằm sát vật khác làm model khó tách người. Tôi không kiểm được model có dự đoán dưới 0,25 ở đó hay không, vì `test_predictions.csv` chỉ lưu dự đoán từ 0,25.
  - **Nhận nhầm (FP)**: `d19_170`, có 2 box car với độ tin cậy khoảng 0,7 ở chỗ không có nhãn. Độ tin cậy 0,7 khá cao, nên có hai giả thuyết: (a) đó là xe thật nhưng bị thiếu nhãn trong test; (b) đó là vật trông giống xe. Xem lại ảnh thì là trường hợp (a): hai box nằm ở mép trái (x 0–44 và 40–74, cao khoảng 24–26 px), đúng chỗ có hai xe ở làn ngược chiều mà tôi bỏ sót khi gán test. Lỗi này nằm ở nhãn test, không ở model. Theo quy tắc, tôi giữ nguyên bộ test đã chốt, nên FP car của round2 bị tính cao hơn thực tế 2 box.
  - **Nhầm lớp**: `d19_272`, có 2 truck bị đoán là car. Lỗi này tính cả là FN cho truck và FP cho car. Giả thuyết: car áp đảo trong dữ liệu train, nên những box mơ hồ bị kéo về car. Trên ảnh: truck thứ nhất (x 151–223) là xe tải trắng có giá chở đồ, bị chiếc sedan phía trước che gần hết phần dưới. Model đoán `car` với conf 0,32 và box lệch xuống thân sedan. Truck thứ hai (x 60–119) là xe thùng trắng ở lề trái, nhìn nghiêng từ xa, dễ trông như van. Model đoán `car` (0,33) với box gần trùng. Cả hai đều là truck bị che hoặc có dáng gần với van chở người, đúng vùng mơ hồ giữa car và truck trong guideline.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**

  | | Số ảnh | Box/ảnh | Ảnh 0 box | Đoạn ghi | Box pedestrian |
  |---|---:|---:|---:|---|---:|
  | round0 (tôi tự chọn) | 20 | 2,1 | 4 | 7 đoạn, chia đều | 6 |
  | round1 (model chọn) | 15 | 4,7 | 0 | 12/15 từ R03, R07, R08 | 5 |
  | round2 (model chọn) | 15 | 2,7 | 2 | 12/15 từ R03, R07, R08 | 3 |

  - **Model dồn vào vài đoạn ghi và vào ảnh đông xe.** Các ảnh bất định nhất đều có 6–7 box. Ảnh càng nhiều vật thì càng dễ có box ở vùng tin cậy trung bình, nên điểm bất định cao. Ngoài ra, các khung hình liên tiếp trong cùng một đoạn ghi rất giống nhau: nếu một cảnh khó với model thì nhiều khung của cảnh đó cùng lên top. Vì vậy cả hai vòng đều có 12/15 ảnh từ R03, R07, R08. Theo `scores.csv` của round0, ba đoạn này có độ bất định trung bình 0,44–0,52 và 3,1–3,8 box mỗi ảnh. R01 chỉ có 0,34 và 2,1 box mỗi ảnh: đường vắng, ít xe hơn. Ngoài ra, R02, R09 và R10 chỉ có 6 khung trong pool (so với 60 khung ở mỗi đoạn kia), và luật cách nhau 3 giây lại loại thêm, nên các đoạn này gần như không thể chiếm nhiều suất.
  - **Lợi**: mỗi ảnh mang nhiều nhãn hơn. Round1 cho 70 box chỉ với 15 ảnh, so với 43 box từ 20 ảnh ở round0. Công duyệt cũng thấp vì model đã đoán đúng phần lớn box (87,5% giữ nguyên ở round1). Việc chọn ảnh tập trung đúng vào những cảnh model còn yếu.
  - **Hại**: ảnh đông xe chủ yếu thêm car, đúng lớp model đã bão hòa, nên AP car không tăng thêm. Pedestrian bị bỏ quên dần: 6 → 5 → 3 box mỗi vòng, truck cũng chỉ 6 → 6 → 5 box. Bốn đoạn R01, R02, R09, R10 chỉ chiếm 3/15 ảnh mỗi vòng, nên dữ liệu kém đa dạng hơn vòng 0. Quy tắc "ảnh không có box nhận 0,5" cũng có thể chiếm suất chọn bằng ảnh trống: round2 có 2 ảnh 0 box.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Test (R04–R06) và pool (R01–R03, R07–R10) không chung đoạn ghi nào. Nhờ vậy model luôn được đo trên cảnh nó chưa từng thấy, và không có chuyện khung hình gần giống nhau nằm ở cả train lẫn test. Đổi lại, kết quả chỉ phản ánh điều kiện của 3 đoạn ghi này. Ảnh trong cùng một đoạn tương quan với nhau, nên 30 ảnh thực chất cho ít thông tin hơn 30 mẫu độc lập.
  - Số vật trong test ít: 6 truck và 9 pedestrian. Một box truck đúng hay sai đã làm recall truck lệch khoảng 0,17, còn một pedestrian làm lệch khoảng 0,11. Vì vậy tôi chỉ coi các thay đổi lớn (như truck +0,314) là đáng tin. Các thay đổi nhỏ (như car ±0,004 giữa các vòng) không đủ để kết luận.
  - Mỗi cấu hình chỉ train một lần với seed 19, nên tôi không ước lượng được độ dao động giữa các lần train.
  - Nhãn test do một người gán theo quy ước riêng, ví dụ xe thùng lồng nhìn từ phía sau là truck. Nhãn thiếu hoặc quy ước lệch, như trường hợp có thể xảy ra ở `d19_170`, sẽ ảnh hưởng trực tiếp đến AP.

- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **round2**. Model đã chọn sẵn 15 ảnh cho round3 nhưng tôi chưa duyệt. Lý do: rubric chỉ yêu cầu đến round2, vòng 3 là tự chọn và không cộng điểm. Ngoài ra, AP car đã đứng yên từ round0, còn với 6 truck và 9 pedestrian trong test thì khó phân biệt thay đổi của một vòng nữa với nhiễu.
  - Nếu có thêm hai giờ, tôi sẽ:
    1. Duyệt 15 ảnh round3 và train lại, kiểm tra xem truck và pedestrian có tăng tiếp không.
    2. Xem lại `d19_170` để xác định FP là do thiếu nhãn hay do model. Nếu là thiếu nhãn, tôi chỉ ghi nhận trong báo cáo và giữ nguyên bộ test đã chốt, vì sửa test sau khi thấy kết quả làm mất giá trị so sánh giữa các vòng.
    3. Thử cách chọn ảnh có ràng buộc đa dạng: giới hạn số ảnh mỗi đoạn ghi và ưu tiên ảnh có dự đoán truck hoặc pedestrian bất định, thay vì chỉ ảnh đông xe.
    4. Train lại cấu hình round2 với 2–3 seed để biết mức dao động thật của AP.
