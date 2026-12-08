# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phan Trọng Hậu · Máy: laptop Intel Core i5-11300H (4 nhân / 8 luồng), RAM 15 GB, GPU NVIDIA GTX 1650 4 GB (không dùng: build CPU) · Engine + phiên bản: llama.cpp b13070 (commit b40e0def7, bản build sẵn `ubuntu-x64`, CPU)
Model: Qwen3-0.6B (tier `smoke`, không phải Qwen3-8B của đề: máy chỉ còn ~4 GB RAM trống và không có base logits 8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b13070, CPU) với **Qwen3-0.6B-Q8_0**, `-np 4`, prompt đặt khối system + tool cố định ở đầu (bố cục A). Q8_0 qua gate; Q4_K_M nhanh hơn ~3× ở decode nhưng **trượt** cả cửa 1 (top-1 84,85 % < 85 %) lẫn cửa 3 (tụt 16,7 điểm), nên không ship Q4_K_M. Trên máy này **không có knee dưới SLO TTFT p95 ≤ 2 s**: ngay mức 0,02 req/s cả ba `-np` đã trượt (p95 4,46 / 3,30 / 2,93 s). `-np 4` cho goodput cao nhất đo được, **0,030 req/s** (ở 0,06 req/s). Kết luận thật: laptop CPU này không phục vụ được SLO 2 s cho prompt 3k token, kể cả với model 0,6B; cần GPU hoặc nới SLO.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | – (không có: mức thấp nhất 0,02 req/s đã trượt; goodput max 0,030 req/s ở `-np 4`) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Qwen3-0.6B và 1.7B: 114.688 B (28 × 8 × 128); 4B và 8B: 147.456 B (36 × 8 × 128); 14B: 163.840 B (40 × 8 × 128). Với Qwen3-0.6B ở `-c 4096`: tính **448,00 MiB**, llama-server (`-v`, dòng `llama_kv_cache: size`) báo **448,0 MiB**; với KV q8_0: 238,00 / 238,0 MiB. Lệch **0,00 %**: Qwen3 là attention chuẩn (GQA, 8 KV head), không sliding window hay layer tuyến tính, nên công thức đúng nguyên. q8_0 là 34 byte cho 32 giá trị (1,0625 byte/giá trị) nên 448 × 1,0625 / 2 = 238 MiB.

## 2 · Thứ tự prompt

Dự đoán ghi trước khi chạy (`results/prediction_task2.txt`): A lấy gần hết khối cố định từ cache, B gần như không; `--cache-reuse 256` cứu được một phần B nhờ KV shift.

Đo 20 lượt, `-np 1`, Qwen3-0.6B-Q4_K_M: TTFT trung vị **A 8015 ms** (prompt_n 42, cache_n 2990), **B reuse 0: 45946 ms** (prompt_n 3018, cache_n 14), **B reuse 256: 42985 ms** (prompt_n 3018, cache_n 14). B chậm hơn A ~5,7 lần. Đọc `cache_n` thấy rõ: B chỉ dùng lại 14 token (template chat trước dòng giờ), phải tính lại toàn bộ 3018 token mỗi lượt. Dự đoán **sai ở nửa sau**: reuse 256 không cứu được B (cache_n vẫn 14; chênh 43 vs 46 s là nhiễu). Lý do: vòng reuse của llama-server chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên token giờ đã đổi ở đầu chặn mọi khớp phía sau. A vẫn tốn 8 s vì máy CPU đang tải nặng lúc đo (xem Giới hạn).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,10; trùng token đầu ≥ 85 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất (BF16). Lý do: model 0,6B nhạy với quant hơn 8B nên nới KLD, nhưng không cho tụt quá 5 điểm trên task LogiX vì đó là việc thật của trợ lý.

Base logits tự tính từ BF16 (8 chunk × 512 token, `data/logix/kld_text.txt`). llama-bench lặp 3 lần.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL Q/base | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-BF16 | 1.12 | 2.1 ± 0.1 | 71 ± 8 | 0 | 100.0 | 1.000 | 21 | qua |
| Qwen3-0.6B-Q8_0 | 0.60 | 4.9 ± 2.6 | 57 ± 3 | 0.0013 | 97.5 | 1.000 | 22 | qua |
| Qwen3-0.6B-Q4_K_M | 0.37 | 15.5 ± 2.8 | 188 ± 45 | 0.0606 | 84.85 | 1.044 | 16 | **trượt** (top-1 < 85 %, tụt 16,7 điểm) |

Quant tăng tốc decode rõ (2,1 → 4,9 → 15,5 t/s): decode bị giới hạn bởi băng thông bộ nhớ, model nhỏ hơn đọc ít byte hơn mỗi token. Về lý thuyết quant **không** tăng tốc prefill (pha compute-bound); trên máy này pp512 của Q4_K_M lại cao hơn hẳn, nhưng độ lệch ±45 t/s và tải nền rất nặng lúc đo (một tiến trình khác ~680 % CPU) làm số tốc độ không đáng tin để kết luận về prefill. Thứ tự giữa các bản cũng có thể bị méo vì tải nền thay đổi giữa các lần đo. Q8_0 hơn BF16 một câu: 30 câu không đủ phân biệt chênh ±1.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson (`steps/4_sweep.py`), Qwen3-0.6B-Q8_0, prefix chung đã warm-up trong mọi slot, `--n-predict 32` với `ignore_eos`, `-c = 4096 × -np`, cùng một chuỗi đến (seed 22) cho mọi mức. Rate 0,02 / 0,04 / 0,06 / 0,1 req/s, **8 request mỗi mức** (ít hơn mặc định 20 để kịp giờ), timeout 180 s. SLO ghi trước: TTFT p95 ≤ 2 s, ITL ≤ 100 ms.

| -np | p95 TTFT tại 0,02 / 0,04 / 0,06 / 0,1 req/s (s) | ITL p50 (ms) | knee | goodput max (req/s) |
|---|---|---|---|---|
| 1 | 4.46 / 9.10 / 7.89 / 9.19 | 57–69 | – | 0.015 |
| 2 | 3.30 / 3.37 / 5.74 / 6.81 | 60 → 117 | – | 0.015 |
| 4 | 2.93 / 2.36 / 1.77 / 1.87 | 58–133 | – | 0.030 |

Knee đọc theo quy tắc của `servekit/load.py`: rate cao nhất còn dưới SLO, quét từ thấp lên, dừng ở lần trượt đầu tiên. Cả ba đường trượt ngay ở 0,02 req/s, nên **không có knee**. Một request chạy một mình đã tốn ~2,0–2,4 s TTFT, sát ngưỡng SLO. Ở `-np 4`, hai mức 0,06 và 0,1 có p95 < 2 s nhưng nằm sau một lần trượt nên không tính: với 8 request, p95 là giá trị lớn nhất, chỉ một request xui là đủ lệch, và việc p95 giảm khi rate tăng là nhiễu, không phải xu hướng.

Giá của việc thêm slot: ITL p50 tăng từ ~60 ms (`-np 1`) lên 102–117 ms (`-np 2`) và tới 133 ms (`-np 4` ở 0,1 req/s), tức vượt ngưỡng ITL 100 ms khi nhiều slot decode cùng lúc. Đổi lại, nhiều slot giúp request mới không phải xếp hàng chờ cả request trước xong, nên p95 TTFT giảm rõ (9,19 → 6,81 → 1,87 s ở 0,1 req/s) và goodput của `-np 4` gấp đôi.

Lần chạy đầu (timeout 30 s, máy đang bị tiến trình khác chiếm CPU) cho ITL ~450 ms và gần như mọi request timeout. Lần thứ hai bị dừng tay sau 2,5 giờ không tiến triển. Log giữ ở `results/logs/task4-run1-timeout30.out` và `task4-run2-killed.out` (không commit). Số trong bảng là lần thứ ba, sau khi máy đã rảnh.

![Knee](../results/sweep.svg)

## Chạy lại

llama.cpp b13070 build sẵn `llama-b13070-bin-ubuntu-x64.tar.gz` (CPU), `export LLAMA_BIN_DIR=<thư mục giải nén>`, rồi:

```bash
python tools/get_models.py --tier smoke    # BF16 + llama-quantize → Q8_0, Q4_K_M
python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf          # 20 lượt, A:0 B:0 B:256, -np 1
python steps/3_quant.py --models models/Qwen3-0.6B-BF16.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-Q4_K_M.gguf \
    --base-model models/Qwen3-0.6B-BF16.gguf --repeats 3                       # -c 512, 8 chunk
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --rates 0.02 0.04 0.06 0.1 --n 8 \
    --timeout 180 --stop-factor 100 --slo-ttft 2 --slo-itl 0.1
```

Cờ llama-server đầy đủ của từng lần chạy được lưu trong trường `argv` của các file `results/*.json`. Mốc thời gian: `gate.json` và dự đoán task 2 ghi lúc 16:02 ngày 08/12, trước task 2 (16:43) và task 3 (17:00).

## Giới hạn

- **Model 0,6B, không phải 8B của đề**; với 8B mỗi request lâu hơn nhiều lần, nên trên máy này càng không đạt SLO.
- **Máy bị tải nền nặng trong task 2 và task 3**: các tiến trình `python3` khác (đến ~680 % CPU, load ~18–22 trên 8 luồng) và Zoom/trình duyệt chạy song song; `ollama serve` cũng chạy nền. Số tốc độ task 3 (tg, pp) và TTFT tuyệt đối của task 2 vì vậy chậm hơn và nhiễu hơn khả năng thật của máy (độ lệch tg Q8_0 ±2,6 t/s). Tỉ lệ A/B ở task 2 và kết quả gate (KLD, task tiếng Việt) không phụ thuộc tốc độ nên vẫn đứng. Task 4 đo khi máy đã rảnh hơn, nhưng Zoom và trình duyệt vẫn chạy.
- **Chỉ dùng CPU**: GTX 1650 4 GB không được dùng (build CPU); với build CUDA, TTFT và knee sẽ khác hẳn.
- **8 request mỗi mức rate**: p95 của 8 giá trị là giá trị lớn nhất, rất nhạy với một request xui; chỉ 4 mức rate.
- llama-bench chỉ lặp 3 lần. Tập KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh). 30 task tiếng Việt chỉ đủ thấy chênh lớn. Cửa 2 (context dài) chưa đo. Không chạy `--trim-demo`.
