# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phan Trọng Hậu (MSSV 2A202603547) · Máy: laptop Intel Core i5-11300H (4 nhân / 8 luồng), RAM 15 GB, GPU NVIDIA GeForce GTX 1650 4 GB (driver 595.104, CUDA 13.2) · Engine + phiên bản: llama.cpp b13070 (commit b40e0def7), bản build sẵn `ubuntu-cuda-12.8-x64`, mọi layer trên GPU (log: `using device CUDA0`)
Model: Qwen3-0.6B (tier `smoke`, không phải Qwen3-8B của đề: GPU chỉ có 4 GB VRAM, Qwen3-8B Q4_K_M nặng 5 GB; không có base logits 8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b13070, CUDA) với **Qwen3-0.6B-Q8_0**, **`-np 1`**, prompt đặt khối system + tool cố định ở đầu (bố cục A). Ở SLO TTFT p95 ≤ 2 s, knee của `-np 1` là **2.0 req/s** (goodput 1,69 req/s), cao hơn `-np 2` và `-np 4` (knee 1.0 req/s); `-np 8` không có knee vì KV của 8 slot (8 × 448 MiB) không vừa 4 GB VRAM. Q8_0 qua gate (mean KLD 0,0015, top-1 97,7 %, tụt 1 câu tiếng Việt); Q4_K_M nhanh hơn 28 % ở decode nhưng **trượt** cửa 3 (tụt 16,7 điểm, 17/30 so với 22/30), nên không ship Q4_K_M.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Qwen3-0.6B và 1.7B: 114.688 B (28 × 8 × 128); 4B và 8B: 147.456 B (36 × 8 × 128); 14B: 163.840 B (40 × 8 × 128). Với Qwen3-0.6B ở `-c 4096`: tính **448,00 MiB**, llama-server (`-v`, dòng `llama_kv_cache: size`) báo **448,0 MiB**; với KV q8_0: 238,00 / 238,0 MiB. Lệch **0,00 %** (cả trên CPU lẫn GPU): Qwen3 là attention chuẩn (GQA, 8 KV head), không sliding window hay layer tuyến tính, nên công thức đúng nguyên. q8_0 là 34 byte cho 32 giá trị (1,0625 byte/giá trị) nên 448 × 1,0625 / 2 = 238 MiB.

## 2 · Thứ tự prompt

Dự đoán ghi trước khi chạy (`results/prediction_task2.txt`, 16:02): A lấy gần hết khối cố định từ cache, B gần như không; `--cache-reuse 256` cứu được một phần B nhờ KV shift.

Đo 20 lượt, `-np 1`, Qwen3-0.6B-Q4_K_M, GPU: TTFT trung vị **A 110 ms** (prompt_n 42, cache_n 2990), **B reuse 0: 4716 ms** (prompt_n 3018, cache_n 14), **B reuse 256: 4721 ms** (prompt_n 3018, cache_n 14). B chậm hơn A ~43 lần. `cache_n` cho thấy B chỉ dùng lại 14 token (template chat trước dòng giờ) và phải tính lại toàn bộ ~3k token mỗi lượt. Dự đoán **sai ở nửa sau**: reuse 256 không cứu được B (cache_n vẫn 14). Vòng reuse của llama-server chỉ bỏ qua token thừa *trong cache*, không bỏ qua token mới *của prompt*, nên token giờ đã đổi ở đầu chặn mọi khớp phía sau.

`--trim-demo` (prompt mới *bỏ* đoạn ghi chú ở đầu thay vì đổi một token): với reuse 0, lượt mới phải tính lại 3000 token (cache_n 3); với reuse 256 chỉ tính 1 token (cache_n 3002), TTFT 0,21 s. Reuse dùng cho trường hợp cắt bớt lịch sử, không cho trường hợp chèn token thay đổi ở đầu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 16:02, trước khi đo): mean KLD ≤ 0,10; trùng token đầu ≥ 85 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất (BF16). Lý do: model 0,6B nhạy với quant hơn 8B nên nới KLD, nhưng không cho tụt quá 5 điểm trên task LogiX vì đó là việc thật của trợ lý.

Base logits tự tính từ BF16 (8 chunk × 512 token, `data/logix/kld_text.txt`). llama-bench lặp 5 lần, GPU.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL Q/base | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-BF16 | 1.12 | 73.4 ± 0.1 | 1633 ± 101 | 0.00003 | 99.76 | 1.000 | 22 | qua |
| Qwen3-0.6B-Q8_0 | 0.60 | 136.7 ± 0.3 | 1044 ± 3 | 0.0015 | 97.75 | 0.999 | 21 | qua |
| Qwen3-0.6B-Q4_K_M | 0.37 | 175.4 ± 0.4 | 1053 ± 4 | 0.0567 | 85.49 | 1.039 | 17 | **trượt** (tụt 16,7 điểm VN) |

Quant tăng tốc **decode** (73 → 137 → 175 t/s): decode bị giới hạn bởi băng thông bộ nhớ, model nhỏ hơn đọc ít byte hơn mỗi token. Quant **không** tăng tốc **prefill**: pp512 của Q8_0 và Q4_K_M như nhau (~1050 t/s), còn BF16 lại nhanh nhất (1633 t/s), vì prefill là phép nhân ma trận lớn (compute-bound) và trên GPU này kernel cho trọng số 16 bit hiệu quả hơn kernel phải giải nén quant. Q4_K_M qua cửa 1 sát nút (top-1 85,49 % ≥ 85 %) nhưng trượt cửa 3: sai các câu cần chép chính xác (biển số, luật COD). Q8_0 kém BF16 một câu: 30 câu không đủ phân biệt chênh ±1.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson (`steps/4_sweep.py`), Qwen3-0.6B-Q8_0, GPU, prefix chung đã warm-up trong mọi slot, `--n-predict 32` với `ignore_eos`, `-c = 4096 × -np`, cùng một chuỗi đến (seed 22) cho mọi mức, **20 request mỗi mức**, rate 0,5 / 1 / 1,5 / 2 / 2,5 / 3 req/s. SLO ghi trước: TTFT p95 ≤ 2 s, ITL ≤ 100 ms.

| -np | p95 TTFT tại 0,5 / 1 / 1,5 / 2 / 2,5 / 3 req/s (s) | ITL p50 (ms) | knee (req/s) | goodput max (req/s) |
|---|---|---|---|---|
| 1 | 0.72 / 0.93 / 1.15 / 1.57 / 2.57 / 3.35 | 12–13 | **2.0** | 1.69 |
| 2 | 0.66 / 1.26 / 2.07 / 3.48 / 4.08 / 5.33 | 15–29 | 1.0 | 1.26 |
| 4 | 0.39 / 0.80 / 2.25 / 3.72 / 4.33 / 5.09 | 20–49 | 1.0 | 1.19 |

Dự đoán trước khi đo (theo README): nhiều slot thắng. **Sai** trên máy này: `-np 1` có knee cao nhất. Với model 0,6B và prefix đã cache, mỗi request chỉ cần ~0,5 s GPU; một slot chạy tuần tự đã gần dùng hết GPU, thêm slot chỉ làm mỗi bước decode chậm hơn (ITL p50 13 → 19 → 40–49 ms) mà không xong thêm request nào mỗi giây (goodput max giảm 1,69 → 1,26 → 1,19). Ở 0,5 req/s, `-np 4` có p95 thấp nhất (0,39 s) vì request đến gần nhau không phải xếp hàng; ưu điểm đó mất khi tải tăng. Ở 3 req/s mọi đường đều có hàng chờ dài ra. ITL luôn dưới 100 ms với `-np` ≤ 4.

`-np 8` (tuỳ chọn, cùng lượt đo, tách ra `results/optional/sweep_np8.json` vì chỉ đo được 3 mức): ITL 165–433 ms, p95 5,6 s ngay ở 0,5 req/s. KV 8 × 4096 × 112 KiB = 3,5 GiB cộng 0,6 GiB trọng số vượt 4 GB VRAM, nên một phần phải nằm ở RAM host.

![Knee](../results/sweep.svg)

## So với CPU

Lần đo đầu dùng bản build CPU (`results/cpu/`, cùng model, cùng gate) trong lúc máy bị các tiến trình khác chiếm ~680 % CPU: Q8_0 decode 4,9 t/s, A/B TTFT 8,0 / 45,9 s, và không `-np` nào có knee (trượt SLO ngay ở 0,02 req/s). Chuyển sang GPU, Q8_0 decode nhanh ~28 lần và knee lên 2,0 req/s. Kết luận gate giống nhau trên cả hai lần đo (Q8_0 qua, Q4_K_M trượt cửa 3), vì KLD và điểm tiếng Việt không phụ thuộc tốc độ.

## Tuỳ chọn (không chấm)

| Thí nghiệm | Kết quả | File |
|---|---|---|
| `--trim-demo` | reuse 256: cache_n 3002, TTFT 0,21 s; reuse 0: tính lại 3000 token | `results/prompt_order.json` |
| `-np 8` | không knee, ITL 165–433 ms (KV tràn VRAM) | `results/optional/sweep_np8.json` |
| `--prefix unique` (`-np 2 4`) | không knee: mỗi request ~3k token prefill lạnh, p95 13,5 / 12,8 s ngay ở 0,094 req/s; prefix cache là điều kiện để đạt SLO | `results/optional/sweep_unique.json` |
| `--burstiness 0.5` (`-np 2 4`) | knee rơi xuống 0,77 req/s cho cả hai: tải dồn cục cần dư năng lực ~2,5× | `results/optional/sweep_burst.json` |
| KV q8_0 (`--kv-type q8_0`, `-np 2 4`, cờ mới thêm vào `steps/4_sweep.py`) | knee 2,94 req/s cho cả hai, ITL 13–23 ms. Cao hơn knee f16 cùng `-np` (1,0) ở lượt chính; hai lượt chạy khác thời điểm và lượt KV q8_0 chạy khi máy còn thiếu RAM, nên chênh này chưa đủ tin để kết luận KV q8_0 tăng knee. Lợi ích chắc chắn: KV nhỏ gần một nửa (238 vs 448 MiB mỗi 4k), đủ chỗ cho ~2× slot trong cùng VRAM | `results/optional/sweep_kvq8.json` |
| Cửa 2 · needle (`tools/needle.py`, mới) | **18/18 đúng**: Q8_0 và Q4_K_M đều tìm đúng mã ở 8k, 16k và 32k token, độ sâu 10/50/90 %. Cửa 2 không phân biệt được hai bản quant ở model này; Q4_K_M vẫn trượt gate vì cửa 3. Ở 32k mỗi câu mất ~3–4 phút (KV ~3,5 GiB tràn khỏi 4 GB VRAM) | `results/optional/needle.json` |
| $/1M token tại knee | giả định thuê GPU cỡ GTX 1650 giá $0,10/giờ: tại knee `-np 1` goodput 1,69 req/s × 32 token ra ≈ 54 token/s ≈ **$0,51 / 1M token đầu ra** (chưa tính ~3k token vào mỗi request, phần lớn lấy từ cache) | tính tay từ `results/sweep.json` |

## Chạy lại

llama.cpp b13070 build sẵn `llama-b13070-bin-ubuntu-cuda-12.8-x64.tar.gz` + `cudart-llama-b13070-bin-ubuntu-cuda-12.8-x64.tar.gz` (chép `libcudart*` vào cùng thư mục), `export LLAMA_BIN_DIR=<thư mục> LD_LIBRARY_PATH=$LLAMA_BIN_DIR`, rồi:

```bash
python tools/get_models.py --tier smoke    # BF16 + llama-quantize → Q8_0, Q4_K_M
python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --trim-demo     # 20 lượt, A:0 B:0 B:256, -np 1
python steps/3_quant.py --models models/Qwen3-0.6B-BF16.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-Q4_K_M.gguf \
    --base-model models/Qwen3-0.6B-BF16.gguf --repeats 5                              # -c 512, 8 chunk
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 8 --rates 0.5 1 1.5 2 2.5 3 --stop-factor 100 --timeout 120
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 2 4 --prefix unique      # và --burstiness 0.5, --kv-type q8_0
python tools/needle.py --models models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-Q4_K_M.gguf --lengths 8192 16384 32000
```

Cờ llama-server đầy đủ của từng lần chạy được lưu trong trường `argv` của các file `results/*.json`. Mốc thời gian: `gate.json` và dự đoán task 2 ghi lúc 16:02 ngày 08/12, trước mọi lần đo task 2 và task 3.

## Giới hạn

- **Model 0,6B, không phải 8B của đề.** Với 8B mỗi request lâu hơn nhiều lần (và không vừa 4 GB VRAM), knee sẽ thấp hơn hẳn và thứ tự các `-np` có thể khác.
- **Máy dùng chung:** trình duyệt, Zoom và `ollama serve` chạy song song; RAM có lúc cạn (một lượt chạy bị dừng vì thiếu RAM). Hai lượt sweep khác thời điểm cho knee khác nhau ở cùng `-np` (xem dòng KV q8_0), nên knee chỉ nên đọc với sai số cỡ ±1 mức rate.
- **20 request mỗi mức rate**: p95 của 20 giá trị là giá trị thứ 19, nhạy với vài request xui.
- Gate và dự đoán được ghi trước lượt đo CPU; lượt đo GPU dùng lại đúng các ngưỡng đó, nhưng lúc chạy lại trên GPU chúng tôi đã biết kết quả CPU.
- Tập KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh). 30 task tiếng Việt chỉ đủ thấy chênh lớn. Cửa 2 chỉ có 3 vị trí × 3 độ dài với một kiểu kim đơn giản (mã chữ-số), dễ hơn nhiều so với truy xuất thật.
- Giá $/1M token là giả định, không phải giá thuê thật.
