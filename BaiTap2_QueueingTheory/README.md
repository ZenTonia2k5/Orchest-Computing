# Bài tập 2 – Phân tích Orchest Computing bằng mô hình hệ thống hàng

Thư mục này chứa mã nguồn, dữ liệu đo và kết quả cho Bài tập 2 (Đánh giá hiệu năng hệ thống máy tính).
Báo cáo: [BaoCao_BaiTap2.md](BaoCao_BaiTap2.md).

| File | Nội dung |
|---|---|
| `run_cpu_worker.py` | Chạy một WorkerNode Orchest chỉ dùng CPU (stage 1 của pipeline) |
| `measure_orchest.py` | Đo có kiểm soát trên Orchest thật: `profile` (thời gian phục vụ, từng stage, từng token) và `load` (hàng FCFS + luồng đến Poisson) |
| `run_all_measurements.sh` | Chạy `profile` rồi `load` ở ρ ≈ 0.4 / 0.6 / 0.8 |
| `queue_models.py` | Công thức giải tích (M/M/1, M/G/1 P-K, M/D/1, M/M/c, Allen-Cunneen, M/M/1/K) và mô hình SimPy (G/G/c/K, mạng pipeline cấp token có phản hồi) |
| `analyze.py` | Ước lượng tham số, kiểm chứng baseline, 6 kịch bản A–F, vẽ hình |
| `data/` | Số liệu đo (CSV, không chứa dữ liệu nhạy cảm: chỉ id prompt công khai, số token, mốc thời gian) |
| `results/analysis_results.json` | Toàn bộ kết quả số |
| `figures/` | Hình trong báo cáo |

## Chạy lại

Yêu cầu: Python 3.12, `torch`, `transformers`, `simpy`, `numpy`, `scipy`, `pandas`, `matplotlib`;
model `Qwen/Qwen2.5-0.5B-Instruct` có sẵn trong cache HuggingFace.

Chỉ phân tích lại từ dữ liệu đã đo (vài phút, không cần GPU):

```powershell
python BaiTap2_QueueingTheory/analyze.py
```

Đo lại từ đầu (khoảng 70 phút trên laptop i7-14650HX + RTX 4060):

```powershell
$env:ORCHEST_MODELS_DIR="$HOME\.cache\huggingface\hub"; $env:HF_HUB_OFFLINE="1"
python BaiTap2_QueueingTheory/run_cpu_worker.py --port 5555      # cửa sổ 1
bash BaiTap2_QueueingTheory/run_all_measurements.sh               # cửa sổ 2
python BaiTap2_QueueingTheory/analyze.py
```

Mọi bộ sinh ngẫu nhiên dùng seed cố định (2026) nên phần SimPy/giải tích cho kết quả giống hệt khi chạy lại;
phần đo phần cứng sẽ dao động vài phần trăm theo nhiệt độ/tải máy.
