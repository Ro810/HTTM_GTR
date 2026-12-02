# GTR-APCM: hướng dẫn chạy và tiêu chí quyết định

> Giao thức hiện tại (`val_mse_v2`): loss FD5L1 vẫn dùng để cập nhật trọng số,
> nhưng early stopping, checkpoint và chọn biến thể đều dùng **validation MSE**.
> Test chỉ chạy đúng một lần sau khi đã nạp checkpoint tốt nhất. Kết quả mới
> được tách vào `results_apcm_mse/`; `results_apcm/` là kết quả giao thức cũ,
> không được trộn vào bảng cuối.

`GTRAPCM` giữ nguyên đường dự báo của GTR và thêm **Adaptive Partial Channel Mixing** (APCM):

- chia cửa sổ thành patch không chồng lấn;
- dùng giá trị thời gian và biên độ FFT để định tuyến;
- gom kênh vào nhiều latent group theo từng sample/patch;
- chỉ thêm một residual correction vào biểu diễn GTR;
- khởi tạo correction bằng 0, vì vậy mô hình bắt đầu đúng tại baseline GTR.

APCM khác GTA của tác giả: GTA nén tất cả kênh thành một token rồi broadcast lại, còn APCM dùng nhiều nhóm động và giữ correction riêng cho từng kênh.

## 1. Kiểm tra cài đặt

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest tests/test_gtr_apcm.py -q
```

## 2. Sàng lọc nhanh

Chạy tuần tự GTR, GTA và APCM trên Electricity-96 và PEMS08-12, seed 2024:

```bash
python utils/run_apcm_experiments.py --stage screen
```

Kết quả nằm trong `results_apcm_mse/runs.jsonl`, log đầy đủ nằm trong
`results_apcm_mse/logs/`. Có thể dừng và chạy lại; job hoàn thành sẽ được bỏ qua.

Tổng hợp MSE/MAE, phần trăm cải thiện ghép cặp cùng seed và số seed thắng GTR:

```bash
python utils/summarize_apcm.py
```

Nếu máy yếu, chạy riêng Electricity:

```bash
python utils/run_apcm_experiments.py --stage screen --only Electricity
```

## 3. Xác nhận ba seed

Chỉ mở rộng khi APCM thắng GTR ở bước sàng lọc:

```bash
python utils/run_apcm_experiments.py --stage full --only Electricity,Traffic --variants GTR,GTA,APCM
```

Xác nhận riêng một horizon trước khi chạy toàn bộ lưới:

```bash
python utils/run_apcm_experiments.py --stage full --only PEMS08 \
  --pred_lens 12 --variants GTR,APCM --seeds 2024,2025,2026
```

Để chạy ablation không dùng FFT:

```bash
python utils/run_apcm_experiments.py --stage full --only Electricity --variants APCM,APCM-noFFT
```

## 4. Lệnh chạy trực tiếp

```bash
python -u run.py \
  --is_training 1 --root_path ./dataset/ --data_path electricity.csv \
  --model_id Electricity_96_96_APCM --model GTRAPCM --data custom \
  --features M --seq_len 96 --pred_len 96 --enc_in 321 --cycle 168 \
  --apcm_patch_len 16 --apcm_dim 32 --apcm_latents 8 \
  --apcm_dropout 0.1 --apcm_temperature 0.2 --apcm_spectral 1 \
  --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.003 \
  --random_seed 2024 --num_workers 0
```

## 5. Quy tắc báo cáo

So sánh tối thiểu:

1. `GTR`: mô hình chính của tác giả.
2. `GTA`: inter-channel baseline trong phụ lục tác giả (`--model GTR --gtr_agg 1`).
3. `GTRAPCM`: phương pháp đề xuất.

Không kết luận từ một seed. Báo trung bình và độ lệch chuẩn của MSE/MAE qua seed 2024, 2025, 2026. Chỉ tuyên bố cải thiện ổn định nếu APCM tốt hơn GTR ở ít nhất 2/3 seed và MSE trung bình thấp hơn độ dao động giữa các seed.

Ba ứng viên `GTR-FD5L1`, `APCM-FD5L1`, `APCM-CE-FD5L1` chỉ được so trên
cùng tập seed. Lệnh chọn cuối là:

```powershell
python utils/select_apcm_plus.py --loss FD5L1 --selection_seeds 2024,2025,2026
```

Nếu một ứng viên thiếu seed, cấu hình đó bị bỏ qua và in `SKIP`, thay vì lấy
trung bình lệch số lần chạy. Cột `selection_seeds` và `report_seeds` trong CSV
cho biết chính xác seed nào đã dùng.

Trên Windows PowerShell, chạy các bộ nhanh trước (không có Traffic) bằng:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/APCM_PLUS/run_all.ps1 stage1
powershell -ExecutionPolicy Bypass -File scripts/APCM_PLUS/run_all.ps1 stage2
```

Chạy lại cùng lệnh sẽ tự bỏ qua job đã có trong `runs.jsonl`. Traffic để sau:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/APCM_PLUS/run_all.ps1 stage3
```

## 6. Thử nghiệm mới (12/11/2026): APCM-NE và tắt RevIN

**APCM-NE** (`--apcm_node_emb 1`): thêm cho mỗi kênh một vector định danh học được, cộng một điểm "ái lực tĩnh" giữa kênh và nhóm vào bước gom nhóm. APCM gốc chỉ nhóm kênh theo hình dạng patch nên không học được quan hệ cố định giữa các cảm biến. Trọng số của phần tĩnh khởi tạo bằng 0, nên lúc đầu APCM-NE trùng APCM (đã có test). Chi phí thêm: C × 32 + 1 tham số.

**GTR-noRevIN, APCM-noRevIN**: tắt RevIN theo ablation của chính tác giả (Bảng 8, trang 18), nơi Electricity cho MSE tốt hơn khi tắt RevIN. Phải chạy cả GTR và APCM để so công bằng.

Kiểm tra cài đặt:

```bash
python -m pytest tests/test_gtr_apcm.py -q   # 5 test
```

Sàng lọc 1 seed (GTR và APCM seed 2024 đã có trong runs.jsonl nên không chạy lại):

```bash
# APCM-NE: PEMS04 và PEMS08 ở horizon 12, 96; Traffic và Electricity ở horizon 96 (6 lần chạy)
python utils/run_apcm_experiments.py --stage full --only PEMS04,PEMS08,Traffic,Electricity \
  --pred_lens 12,96 --seeds 2024 --variants APCM-NE

# Tắt RevIN trên Electricity, horizon 96 và 336 (4 lần chạy)
python utils/run_apcm_experiments.py --stage full --only Electricity \
  --pred_lens 96,336 --seeds 2024 --variants GTR-noRevIN,APCM-noRevIN

python utils/summarize_apcm.py
```

Quy tắc dừng, đặt trước khi chạy:

- APCM-NE chỉ chạy đủ 3 seed nếu có MSE thấp hơn APCM (cùng seed 2024) ở ít nhất 4/5 cấu hình PEMS04, PEMS08 và Traffic. Ngược lại thì bỏ.
- Tắt RevIN chỉ dùng nếu APCM-noRevIN thấp hơn APCM ở cả hai horizon. Khi báo cáo phải ghi rõ đây là đổi cấu hình theo Bảng 8, không phải cải tiến phương pháp.

Ước lượng thời gian trên GPU (theo thời gian/epoch cũ): PEMS khoảng 3–5 phút mỗi lần, Electricity khoảng 10 phút, Traffic-96 khoảng 1,5 giờ.

## 7. Tinh chỉnh theo từng dataset (22/11/2026)

Mục tiêu: đưa ETTm1, ETTm2, PEMS03, Electricity và Weather lên mức giảm MSE
trung bình ít nhất 0.01 so với GTR chạy lại cùng seed. Mỗi dataset chọn **một**
phương án cho cả bốn horizon, chỉ dựa trên validation MSE.

Phương án mới trong `utils/run_apcm_experiments.py`:

| Hướng | Phương án | Cờ thêm | Dataset |
|---|---|---|---|
| Hàm loss | `GTR-MAE`, `GTR-HY`, `GTR-FD8`, `APCM-CE-FD8`, `APCM-CE-HY` (đã có sẵn) | | ETTm1, ETTm2, Weather |
| Learning rate | `GTR-FD5L1`, `APCM-FD5L1`, `APCM-CE-FD5L1` kèm hậu tố `-LR5e4` hoặc `-LR2e3` | `--learning_rate 0.0005` / `0.002` | ETTm1, ETTm2, Weather |
| Tắt RevIN | `GTR-FD5L1-noRevIN`, `APCM-CE-FD5L1-noRevIN` | `--use_revin 0` | Electricity |
| Sức chứa APCM | `APCM-FD5L1-K4`, `APCM-FD5L1-K16`, `APCM-FD5L1-P8` | `--apcm_latents 4/16`, `--apcm_patch_len 8` | PEMS03 |
| A. Chu kỳ tương lai | hậu tố `-FC` trên GTR-FD5L1, APCM-FD5L1, APCM-CE-FD5L1 | `--future_cycle 1` | cả 5 dataset |
| B. Trung bình trọng số | hậu tố `-EMA`, kết hợp `-FC-EMA` | `--ema_decay 0.999` | cả 5 dataset |

GTR-FD5L1 cũng được thử learning rate để baseline có cùng ngân sách tinh chỉnh.

**A. Chu kỳ tương lai (`--future_cycle 1`).** GTR gốc chỉ tra bảng chu kỳ `Q` cho
cửa sổ đầu vào. Khi bật cờ, mô hình trừ `Q` của cửa sổ đầu vào khỏi input (chỉ
học phần dư không theo chu kỳ), rồi cộng `Q` tại các vị trí
`cycle_index + seq_len … + seq_len + pred_len` vào đầu ra trước khi đảo RevIN.
Vì `Q` khởi tạo bằng 0, mô hình lúc bắt đầu trùng GTR (có test), và không thêm
tham số. Ý tưởng tương tự CycleNet (NeurIPS 2024).

**B. EMA (`--ema_decay 0.999`).** Giữ trung bình động của trọng số, hệ số khởi
động `min(0.999, (1+n)/(10+n))`. Validation, checkpoint và test dùng trọng số
EMA; vẫn là một mô hình, không phải ensemble.
`GTR-noRevIN` chỉ để tham khảo, không phải ứng viên.

Chạy (tự bỏ qua job đã có trong `runs.jsonl`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/APCM_TUNING/run_all.ps1 stage1  # ETTm1, ETTm2: 408 job, ~7,5 giờ
powershell -ExecutionPolicy Bypass -File scripts/APCM_TUNING/run_all.ps1 stage2  # PEMS03: 149 job, ~12,5 giờ
powershell -ExecutionPolicy Bypass -File scripts/APCM_TUNING/run_all.ps1 stage3  # Electricity: 148 job, ~20 giờ
powershell -ExecutionPolicy Bypass -File scripts/APCM_TUNING/run_all.ps1 stage4  # Weather: 204 job, ~7 giờ
powershell -ExecutionPolicy Bypass -File scripts/APCM_TUNING/run_all.ps1 select  # chỉ chạy lại bước chọn
```

Trên Linux/macOS dùng `bash scripts/APCM_TUNING/run_all.sh stage1` với cùng tên stage.

Chọn theo dataset (script tự gọi sau mỗi stage):

```bash
python utils/select_apcm_plus.py --per_dataset --only ETTm1,ETTm2 \
  --candidates <danh sách ứng viên> --selection_seeds 2024,2025,2026 --tag ett
```

Điểm của mỗi ứng viên là trung bình qua các horizon của
(validation MSE ứng viên ÷ validation MSE ứng viên đầu tiên). Ứng viên có điểm
thấp nhất được chọn. Test MSE/MAE chỉ được đọc sau khi đã chọn. Kết quả nằm ở
`results_apcm_mse/per_dataset_<tag>.txt` và `.csv`. Cột `dMSE/GTR` là mức giảm
MSE trung bình so với GTR cùng seed, cột cuối đánh dấu có đạt 0.01 hay không.

Quy tắc đặt trước khi chạy:

- Danh sách ứng viên cố định như trong `scripts/APCM_TUNING/run_all.ps1`, không thêm bớt sau khi thấy kết quả test.
- Chỉ báo cáo phương án do validation chọn, đủ 3 seed và 4 horizon.
- Tắt RevIN phải ghi rõ là đổi cấu hình theo Bảng 8 của tác giả.

## 8. CT-APCM: gom nhóm theo cả kênh và thời gian (01/12/2026)

APCM gốc chỉ gom C kênh trong từng patch, nên khi C nhỏ (ETT có C = 7, nhỏ hơn
K = 8) việc gom nhóm mất ý nghĩa và APCM không thấy được quan hệ trễ giữa các
kênh. Cờ `--apcm_mix_time` thêm cách gom toàn bộ C × P token (kênh, patch) của
cửa sổ quá khứ vào K nhóm, kèm embedding vị trí patch:

- `0`: APCM gốc (mặc định, không đổi gì).
- `1`: CT-APCM thuần, nhóm theo cả cửa sổ thay cho nhóm theo từng patch. Dùng
  làm ablation; có thể làm kém các bộ nhiều kênh vì chỉ còn K nhóm cho cả cửa sổ.
- `2`: CT-APCM lai, giữ nguyên APCM gốc và cộng thêm một nhánh theo cả cửa sổ
  (query và decoder riêng, decoder khởi tạo bằng 0, thêm 976 tham số). Lúc khởi
  tạo mô hình đúng bằng APCM gốc; nhánh mới chỉ hoạt động khi giúp giảm loss.

Biến thể: `APCM-CTH`, `APCM-CTH-FD5L1` (bản lai) và `APCM-CT`, `APCM-CT-FD5L1`
(bản thuần), mỗi bản train bằng MSE và FD-L1.

```bash
# Kiểm tra cài đặt
python -m pytest tests/test_gtr_apcm.py -q

# Bước 1: ETTh1, ETTm1 và PEMS08 (canh chừng bộ nhiều kênh), seed 2024.
# APCM được thêm để có mốc train bằng MSE trên PEMS08; các lần đã chạy sẽ tự bỏ qua.
python utils/run_apcm_experiments.py --stage full --only ETTh1,ETTm1,PEMS08 \
  --variants APCM,APCM-CTH,APCM-CTH-FD5L1 --seeds 2024
```

Mốc so sánh seed 2024: GTR, GTR-FD5L1, APCM, APCM-FD5L1 của ETT trong
`results_apcm_mse/runs.jsonl`; APCM-FD5L1 của PEMS08 (đủ 4 horizon) trong
`../runs.jsonl`. Chỉ chạy tiếp các bộ khác (ETTh2, ETTm2, Solar, Traffic,
PEMS03/04/07) khi bản lai thắng APCM trên ETT và không kém APCM trên PEMS08;
khi đó phải chạy cùng một cấu hình cho mọi bộ, không chọn riêng theo dataset.

## 9. APCM theo thành phần tần số (kênh ảo) (02/12/2026)

Với bộ ít kênh, APCM gốc trộn trực tiếp các chuỗi thô, vốn tương quan yếu. Cờ
`--apcm_components` tách mỗi kênh thành M dải tần (chia các bin rFFT theo thang
log; dải thấp nhất chứa trung bình và xu hướng), trộn C × M "kênh ảo" rồi cộng
phần hiệu chỉnh của các dải về lại kênh gốc. Mỗi token có thêm embedding của dải.

- `0`: tắt (mặc định).
- `M > 0`: cố định M dải.
- `-1`: quy tắc chung cho mọi bộ, M = min(4, ⌈64 / C⌉). ETT (C = 7) và Weather
  (C = 21) có M = 4; Solar, Traffic, PEMS có M = 1 và chạy **đúng APCM gốc**
  (không tạo tham số mới), nên kết quả các bộ nhiều kênh không đổi.

Decoder vẫn khởi tạo bằng 0 nên mô hình bắt đầu đúng bằng GTR. Biến thể:
`APCM-VC` (MSE) và `APCM-VC-FD5L1` (FD-L1).

```powershell
python -m pytest tests/test_gtr_apcm.py -q
python utils/run_apcm_experiments.py --stage full --only ETTh1,ETTh2,ETTm1,ETTm2,Weather --variants APCM-VC-FD5L1 --seeds 2024
```

Tiêu chí chốt trước khi chạy: APCM-VC-FD5L1 phải có MSE trung bình 4 horizon
thấp hơn GTR-FD5L1 cùng seed trên đa số trong 5 bộ ít kênh. Đạt thì chạy thêm
seed 2025, 2026 rồi mới đưa vào bài. Không cần chạy lại các bộ nhiều kênh vì ở
đó mô hình trùng với APCM gốc.

## 10. Khởi tạo từ GTR-FD5L1 và train theo giai đoạn (02/12/2026)

Khi train chung từ đầu, nhánh APCM có thể làm nhiễu việc học của phần GTR, nên
trên ETT APCM-FD5L1 thua GTR-FD5L1 khoảng 1%. Biến thể `-WS`:

1. Nạp checkpoint GTR-FD5L1 đã train của cùng bộ, horizon, seed (`--init_from`).
   Nhánh APCM vẫn khởi tạo bằng 0 nên mô hình lúc đầu đúng bằng GTR-FD5L1.
2. Mô hình khởi tạo này là checkpoint ứng viên đầu tiên của early stopping, nên
   mô hình được chọn gần như không có validation MSE cao hơn GTR-FD5L1
   (dòng `Warm start | Vali MSE` trong log, trường `init_vali_mse` trong kết quả).
   Validation loader của code gốc xáo trộn và bỏ batch cuối, nên cùng một
   checkpoint có thể cho validation MSE lệch khoảng 1% giữa hai lần đánh giá.
3. 3 epoch đầu chỉ train nhánh APCM (`--freeze_base_epochs 3`); sau đó train cả
   mô hình, phần GTR với learning rate bằng 0.1 lần (`--base_lr_scale 0.1`).

Cấu hình này chốt trước, dùng chung cho mọi bộ. Runner tự tìm checkpoint
`checkpoints/APCM_MSESEL_<bộ>_<horizon>_GTR-FD5L1_s<seed>_GTR_.../checkpoint.pth`;
nếu thiếu thì train GTR-FD5L1 trước (kết quả train lại ghi với variant
`GTR-FD5L1-ckpt` nếu đã có kết quả cũ, để so sánh đúng cặp).

```powershell
python -m pytest tests -q
python utils/run_apcm_experiments.py --stage full --only ETTh1,ETTh2,ETTm1,ETTm2 --variants APCM-VC-FD5L1-WS --seeds 2024
```

Tiêu chí chốt trước: APCM-VC-FD5L1-WS có MSE trung bình 4 horizon thấp hơn
GTR-FD5L1 (cùng checkpoint gốc) trên ít nhất 3/4 bộ ETT. Đạt thì chạy 3 seed,
rồi chạy cùng cấu hình cho mọi bộ còn lại (Solar, Traffic, PEMS) vì cách train
thay đổi so với APCM gốc.

## 11. Một cấu hình cho mọi bộ: VC 4 thành phần + warm start (02/12/2026)

Bản `APCM-VC-FD5L1-WS` thắng GTR-FD5L1 trên ETT và Weather nhưng trên các bộ
nhiều kênh giảm ít hơn APCM-FD5L1 train chung (PEMS08: 9.4% so với 16.9%).
Ba biến thể sau dùng **cùng một cấu hình cho mọi bộ**, không chia theo số kênh:

| Variant | Thành phần | Sau 3 epoch khóa GTR |
|---|---|---|
| `APCM-VC4-FD5L1-WSF` (U1) | luôn 4 (`--apcm_components 4`) | GTR học với learning rate đầy đủ (`--base_lr_scale 1.0`) |
| `APCM-VC4-FD5L1-WS` (U2) | luôn 4 | GTR học với 0.1 lần learning rate |
| `APCM-VC4-FD5L1` (U3) | luôn 4 | không warm start, train chung từ đầu |

Sàng lọc (seed 2024) trên ETTh2, ETTm2, PEMS08, Solar:

```powershell
python utils/run_apcm_experiments.py --stage full --only ETTh2,ETTm2,PEMS08,Solar --variants APCM-VC4-FD5L1-WSF,APCM-VC4-FD5L1-WS,APCM-VC4-FD5L1 --seeds 2024
```

Tiêu chí chốt trước (chọn bằng MSE trung bình 4 horizon trên validation, không
xem test): cấu hình được chọn phải thắng GTR-FD5L1 trên cả ETTh2 và ETTm2, và
trên PEMS08, Solar không kém APCM-FD5L1 quá khoảng 1%. Đạt thì chạy 3 seed trên
mọi bộ với đúng cấu hình đó.

## 12. Validation cố định và tốc độ học trung gian cho GTR (02/12/2026)

**Validation cố định (`--protocol v3`).** Loader validation của code gốc xáo
trộn và bỏ batch cuối, nên cùng một checkpoint cho validation MSE lệch khoảng
1% giữa hai lần đánh giá và việc chọn checkpoint bị nhiễu. Với `--protocol v3`
runner thêm `--val_fixed 1` cho mọi lần chạy: validation đánh giá đủ mẫu, đúng
thứ tự. Đây là sửa quy trình đánh giá, áp dụng cho mọi mô hình kể cả GTR và
GTR-FD5L1, nên baseline cũng phải chạy lại với v3. Kết quả v3 ghi vào
`results_valfix/`, checkpoint có tiền tố `APCM_VALFIX_`; kết quả và checkpoint
v2 (`results_apcm_mse/`, `APCM_MSESEL_`) không bị dùng lại hay ghi đè.

**Tốc độ học trung gian.** Hai biến thể mới chỉ khác `APCM-VC4-FD5L1-WS` ở hệ
số learning rate của GTR sau 3 epoch khóa:

| Variant | Learning rate của GTR sau khi khóa |
|---|---|
| `APCM-VC4-FD5L1-WS` | 0.1 lần |
| `APCM-VC4-FD5L1-WS3` | 0.3 lần |
| `APCM-VC4-FD5L1-WS5` | 0.5 lần |
| `APCM-VC4-FD5L1-WSF` | 1.0 lần (đầy đủ) |

Sàng lọc (seed 2024). GTR-FD5L1 v3 được train tự động trước biến thể warm start
đầu tiên của mỗi bộ và horizon:

```powershell
python utils/run_apcm_experiments.py --protocol v3 --stage full --only ETTh1,ETTm2,PEMS08 --variants GTR-FD5L1,APCM-VC4-FD5L1-WS,APCM-VC4-FD5L1-WS3,APCM-VC4-FD5L1-WS5,APCM-VC4-FD5L1-WSF --seeds 2024
```

Chọn một hệ số dùng cho mọi bộ: hệ số thắng GTR-FD5L1 (v3) trên cả ETTh1 và
ETTm2 và có mức giảm lớn nhất trên PEMS08. Sau đó chạy hệ số đó cùng
GTR-FD5L1 v3 trên mọi bộ: 3 seed cho ETT và Weather, seed 2024 cho các bộ còn lại.
