# Hướng dẫn chạy benchmark trên phần cứng thật (Orchest)

Tài liệu này dành cho nhóm, để đo hệ thống trên **2 máy** (host: laptop RTX 4060; worker:
MacBook M1 8 GB) hoặc **nhiều máy hơn**, rồi đưa kết quả vào báo cáo. Mọi lệnh chạy từ thư mục
gốc của repo (`D:\GitHub\Orchest-Computing`). Mỗi lệnh viết trên một dòng để dán được vào
PowerShell, cmd hay Terminal như nhau.

## 1. Đo để trả lời câu hỏi gì

| # | Câu hỏi | Chỉ số | Công cụ |
|---|---------|--------|---------|
| H1 | Mô hình chi phí dự đoán đúng đến đâu? | TTFT đo được so với `predicted_ms` của từng plan, sai số % | `measure_hardware.py latency` |
| H2 | Plan Orchest chọn có thật sự nhanh nhất không? | Physical regret: TTFT của plan Orchest trừ TTFT của plan tốt nhất đo được (kèm khoảng tin cậy 95%) | `measure_hardware.py latency` |
| H3 | Ràng buộc bộ nhớ có đúng không? | False-feasible (dự đoán vừa nhưng OOM khi chạy) và ngược lại | `measure_hardware.py latency` |
| H4 | Chạy phân tán có cho kết quả giống chạy một máy không? | Số prompt khớp hoàn toàn khi decode tham lam, độ lệch logit lớn nhất | `measure_hardware.py fidelity` |
| H5 | Chịu tải nhiều yêu cầu cùng lúc thế nào? | Mô phỏng SimPy chạy lại bằng thời gian **đo được** | `simulate_load.py --trace` |

H1–H4 là **phép đo**. H5 là **mô phỏng** dựa trên số đo thật. Trong báo cáo phải ghi rõ hai
loại này khác nhau.

## 2. Vai trò các máy và điều kiện mạng

* **Host** là máy chạy lệnh đo. Máy này giữ stage chạy cục bộ (nếu plan có), gửi activation
  đến từng worker và nhận kết quả về. Runtime đi theo hình sao: mọi activation đều quay về
  host giữa hai stage. Vì vậy chỉ các đường **host ↔ worker** là quan trọng; worker không nói
  chuyện trực tiếp với nhau.
* **Worker** là mọi máy còn lại. Mỗi worker chạy một tiến trình `worker_node.py` lắng nghe trên
  một cổng TCP (mặc định 5555). Nếu một máy chạy hai worker thì mỗi worker dùng một cổng khác
  nhau, và mỗi worker được tính là một node riêng.
* **Host phải mở được kết nối TCP trực tiếp đến từng worker.** Hợp lệ: cùng mạng LAN/Wi-Fi,
  cùng một VPN (Tailscale, ZeroTier…), hoặc VM trên cloud đã mở cổng 5555. **Không hợp lệ:**
  worker sau NAT chạy bằng reverse tunnel (Colab, `--reverse-tunnel`). Tunnel chỉ tồn tại bên
  trong tiến trình dashboard, còn script đo chạy trong một tiến trình riêng, nên không đo được
  các worker này.
* Tường lửa: trên worker mở cổng **TCP 5555** (vào). Trên host mở **TCP 8000** để worker đăng
  ký (enrol). **UDP 59001** (discovery) là tuỳ chọn.

## 3. Chuẩn bị chung (khoảng 15 phút + 10 phút cho mỗi máy)

1. Trên **mọi máy**: cài Orchest bằng `install.ps1` / `install.sh` hoặc
   `pip install -r requirements.txt`, ở **cùng một commit**. Cắm sạc, tắt ứng dụng nặng.
   Ghi lại cấu hình: tên máy, CPU, GPU, RAM/VRAM, hệ điều hành, phiên bản Python, PyTorch,
   driver, kiểu mạng.
2. Trên **host**: mở dashboard (`python OC/apps/orchest.py` hoặc launcher) để có cluster CA và
   trang Fleet. Ghi lại CA fingerprint đang hiển thị.
3. Trên **mỗi worker**: đăng ký vào cluster rồi chạy worker:
   ```
   python OC/scripts/join_cluster.py --host-url http://<IP host>:8000 --ca-fingerprint "<fingerprint>"
   python OC/apps/worker_node.py --port 5555
   ```
   Worker tự nhận plan (`auto_accept` mặc định bật). Không chạy song song cả ứng dụng
   dashboard và `worker_node.py` trên cùng một cổng.
4. **Tải trước mô hình** trên host và trên mọi worker có thể nhận một stage (dashboard:
   Models → Download), để thời gian tải không bị tính vào phép đo. Mặc định chỉ cho phép
   `Qwen/Qwen2.5-*` và `google/gemma-2-*`; muốn dùng mô hình khác thì đặt biến môi trường
   `ORCHEST_MODEL_ALLOWLIST` trên **mọi máy**.
5. **Đo mạng host ↔ từng worker** và ghi lại:
   * độ trễ: `ping -n 20 <IP worker>` (Windows) hoặc `ping -c 20 <IP>` (macOS/Linux), lấy trung bình;
   * băng thông: chạy `iperf3 -s` trên worker và `iperf3 -c <IP worker> -t 10` trên host.
6. Trước khi đo, tắt Swarm Inference trong dashboard của host (hoặc đóng hẳn dashboard), để
   GPU của host không bị dùng cho việc khác.

## 4. Mô tả các máy: `bench/nodes.json`

Sao chép một file mẫu vào thư mục làm việc `bench/`:

* 2 máy: `OC/scripts/data/team_benchmark/nodes.example.json`
* 4 máy (mẫu cho nhiều máy): `OC/scripts/data/team_benchmark/nodes_4machines.example.json`

Mỗi máy là một mục trong `"nodes"`. **Thứ tự liệt kê** chính là "thứ tự phát hiện" mà baseline
fixed-order sẽ dùng.

```json
"host_rtx4060":  {"device_type": "cuda", "free_mb": 7000, "tflops": 20.0, "ram_mb": 32768, "local": true, "device": "cuda:0"},
"worker_m1":     {"device_type": "mps",  "free_mb": 4500, "tflops": 2.6,  "ram_mb": 8192,  "host": "192.168.1.20", "port": 5555},
"worker_gtx1650":{"device_type": "cuda", "free_mb": 3500, "tflops": 3.0,  "ram_mb": 16384, "host": "192.168.1.21", "port": 5555}
```

* `free_mb` và `tflops`: lấy **số thật** trên trang Fleet (bộ nhớ trống của GPU/MPS, TFLOPs đo
  bằng hardware benchmark). Máy chỉ có CPU: `"device_type": "cpu"`, `free_mb` lấy theo RAM trống.
* Đúng **một** máy có `"local": true` (máy chạy lệnh đo) kèm `"device"` (`cuda:0`, `mps` hoặc
  `cpu`). Mọi máy khác cần `"host"` (IP) và `"port"`.
* `"links"`: `"default"` là đường host ↔ worker điển hình. Đường nào khác hẳn (ví dụ một máy
  dùng Wi-Fi yếu) thì ghi đè bằng khoá `"a->b"` theo tên node.

## 5. Lập các plan cần đo

**Cách A — tự sinh (khuyên dùng khi có từ 3 máy trở lên):**
```
python OC/scripts/predict_hardware_plans.py --generate --model Qwen/Qwen2.5-3B-Instruct --nodes bench/nodes.json --output bench/plans.predicted.json
```
Script sinh tối đa 6 plan khác nhau: plan Orchest (mục tiêu sum), plan Orchest theo mục tiêu
bottleneck, fixed-order DP, máy đơn tốt nhất, chia đều layer, compute-aware. Mỗi plan đã có
sẵn `predicted_ms` và `predicted_feasible`. Các plan trùng nhau chỉ giữ một bản; dùng
`--max-plans` nếu muốn đo ít plan hơn cho nhanh.

**Cách B — dùng mẫu viết tay (khuyên dùng cho 2 máy):** với 2 máy, cách A chỉ sinh được khoảng
3 plan khác nhau. File mẫu `plans_qwen3b.example.json` có 5 plan, trong đó có 2 plan được dự
đoán là **không vừa bộ nhớ**, dùng để kiểm tra H3. Các bước:
1. Sao chép mẫu sang `bench/plans.json` và sửa IP/cổng của worker.
2. Chạy lệnh sau, rồi chép cách chia layer mà nó in ra vào plan `orchest`:
   ```
   python OC/scripts/predict_hardware_plans.py --plans bench/plans.json --nodes bench/nodes.json --suggest
   ```
3. Chạy lại lệnh trên **không có** `--suggest` để ghi `bench/plans.predicted.json` (file gốc
   không bị ghi đè).

Muốn kết hợp cả hai cách: sinh bằng cách A, rồi tự thêm plan vào file. Sau khi thêm, chạy lại
cách B (không có `--suggest`) trên file đó để điền dự đoán cho plan mới.

**Chọn mô hình:** nên chọn mô hình **không vừa trên máy mạnh nhất** (với 2 máy ở đây là 3B),
để các plan thật sự phải chia. Thêm một lượt với mô hình vừa một máy (1.5B) để xem planner có
biết dồn về một máy không (`plans_qwen1p5b.example.json`). Khi có nhiều máy hơn, có thể chọn
mô hình lớn hơn, miễn là tổng bộ nhớ trống của các máy đủ chứa nó.

## 6. Đo độ trễ, regret và bộ nhớ

```
python OC/scripts/measure_hardware.py latency --plans bench/plans.predicted.json --rounds 3 --repeats 10 --warmup 3 --prompt-len 512 --decode-tokens 32 --output bench/hardware_measurements.json
```

* Mỗi vòng xáo trộn thứ tự các plan. Mỗi plan được triển khai lại lên các worker, bỏ 3 yêu cầu
  khởi động, rồi ghi 10 yêu cầu. Physical regret được tính trên nửa số mẫu không dùng để chọn
  plan.
* Thời gian chạy tăng theo số plan và số máy: mỗi lần triển khai phải nạp shard trên mọi máy
  của plan đó. Ước tính 2 máy và 5 plan mất khoảng 30–60 phút; 4 máy và 6 plan khoảng 1–2 giờ.
  Nếu worker đã giữ sẵn đúng shard thì thêm `--no-deploy`, nhưng chỉ dùng khi đo **một** plan.
* Plan bị dự đoán không vừa bộ nhớ có thể làm worker báo OOM. Đó là kết quả cần ghi lại, không
  phải lỗi của phép đo. MacBook (bộ nhớ hợp nhất) có thể dùng swap thay vì báo OOM; khi đó plan
  chạy rất chậm, cần ghi chú lại.
* Không dùng các máy vào việc khác trong lúc đo. Nếu có sự cố (máy ngủ, mạng rớt) thì ghi lại
  và chạy lại cả lệnh, **không xoá riêng từng mẫu**.

## 7. Kiểm tra độ đúng đắn

```
python OC/scripts/measure_hardware.py fidelity --plans bench/plans.predicted.json --reference-device cpu --num-prompts 100 --max-new-tokens 32 --output bench/hardware_fidelity.json
```

Mô hình tham chiếu (nguyên vẹn, chạy trên một máy) được nạp lên `--reference-device` của host.
Nếu mô hình không vừa GPU của host thì dùng `cpu`: chậm hơn nhưng kết quả vẫn so sánh được.
Host cần đủ RAM để giữ cả mô hình (3B ở fp16 khoảng 6–7 GB).

## 8. Mô phỏng tải bằng số đo thật

Cần SimPy (không nằm trong `requirements.txt` của ứng dụng): `pip install simpy`.

```
python OC/scripts/simulate_load.py --trace bench/hardware_measurements.json --plans bench/plans.predicted.json --output bench/load_simulation_trace.json
```

Kết quả cùng định dạng với bản mô phỏng dùng mô hình chi phí trong báo cáo (mục 7.6), nên có
thể đặt hai bản cạnh nhau để so sánh.

## 9. Gửi lại để đưa vào báo cáo

Gửi các file trong `bench/`: `nodes.json`, `plans.predicted.json`, `hardware_measurements.json`,
`hardware_fidelity.json`, `load_simulation_trace.json`, kèm ghi chép cấu hình máy và mạng ở bước
3. Các số liệu này sẽ thay mục "not measured" trong chương System Testing.

Không gửi thư mục `OC/certs`, file `.env` hay token. Các file kết quả không chứa bí mật, nhưng
vẫn nên mở ra xem lại trước khi gửi.
