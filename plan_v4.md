# Plan v2: Từ 58.35 → 70-80 điểm (Phase 1 — AI Race 2026)

> Tổng hợp từ: `ai-race-2026-plan.md` (Phương án B), `ver2_AI Race 2026...md` (đề bài cập nhật 18/07),
> `phase_1/score_phase_1.md` (58.35đ), `phase_1/docker-compose.yml` (config đã nộp),
> phản biện `phase_1/phan_tich_01.txt`, và kiểm chứng trực tiếp source vLLM tag v0.22.1.

---

## 1. Phương án B — làm rõ cơ chế (đã kiểm chứng source v0.22.1)

Config đã nộp (58.35đ) chính là hiện thực của Phương án B. Cơ chế từng flag:

| Flag | Cơ chế thực tế (source v0.22.1) | Đánh giá |
|---|---|---|
| `--quantization=fp8` | Online quant lúc load: weight per-tensor scale, activation dynamic per-token (CUTLASS SM90). Chỉ quantize Linear của 6 attention layer + MLP; **10 ShortConv layer giữ BF16** (không nhận quant_config); lm_head tie-weight không quantize | Đúng như plan, hoạt động tốt |
| `--enable-prefix-caching` | **Bắt buộc phải có** — hybrid model default = off (`model.py:1859`) | Giữ |
| `--mamba-cache-mode=align` | **Thừa về kỹ thuật**: v0.22.1 tự chọn `align` cho LFM2 khi PC bật (`models/config.py:350-365`; LFM2 raise NotImplementedError với mode `all`) | Giữ (tường minh, vô hại) |
| `--enable-chunked-prefill` | Thừa (default True cho generative model) nhưng align bắt buộc chunked prefill → giữ | Giữ |
| `--max-num-batched-tokens=4096` | Default trên GPU <70GiB chỉ 2048 → flag này giúp prompt ~4k prefill 1 chunk | Giữ, nhưng xem thí nghiệm E3 |
| `--max-num-seqs=8` | Default 256; ép 8 → **nghi phạm số 1 của 7 request fail** (Poisson burst > 8 → queueing) | **Đổi thành 16** |
| `--max-model-len=8192` | ~~Trace mới có thể tới ~25k token~~ **ĐÃ GIẢI TỎA bởi spec 19/07** (`grading-workload-spec.json`): max context = 4700 token → 8192 đủ | Đổi thành **16384** (bảo hiểm 3.5×, chi phí ≈ 0; không cần 32768) — xem §8 |
| `--gpu-memory-utilization=0.95` | Model FP8 ~1.3GB + KV 12KB/token → không rủi ro OOM | Giữ |

### ⚠️ Hai giả định trong plan cũ đã bị BÁC khi kiểm chứng source:

1. **"Baseline BTC thiếu align → không có prefix cache"** — SAI. v0.22.1 auto-align cho hybrid khi PC bật; compose mẫu BTC có `--enable-prefix-caching` → baseline cũng có prefix cache. Lợi thế của ta = FP8 + tuning, không phải align.
2. **`--disable-log-requests` ĐÃ BỊ XÓA khỏi v0.22.1** (thay bằng opt-in `--enable-log-requests`, default off). Thêm flag này → argparse lỗi → **container chết lúc start, 0 điểm**. Request logging vốn đã tắt.
3. `pass_config.enable_fusion` không tồn tại (đã tách thành `fuse_norm_quant`, `fuse_act_quant`, `fuse_attn_quant`, `enable_qk_norm_rope_fusion`); pydantic `extra="forbid"` → truyền sai tên = server không boot.

### Prefix cache HIT trên trace mới (mô tả 18/07):

- **Turn 2-6 (83% request): HIT gần toàn bộ history** (block size 16 token, granularity mịn) → chỉ prefill `new_user_tokens` + ≤15 token. Số đo thực tế xác nhận: TTFT p50=58ms không thể đạt nếu full-prefill 4k trên 14 SM (con số xác nhận, xem §9) → **prefix cache đang hoạt động**.
- **Turn 1 (17% request): shared_system_prefix gần như KHÔNG hit** dưới align với chunk 4096 — mamba state chỉ được lưu tại cuối chunk (~vị trí 4000, nằm trong phần per-conversation riêng), boundary của S không có state → hit = 0 → turn 1 chịu full prefill. Đòn bẩy chưa khai thác: **giảm max-num-batched-tokens (1024/512)** để tạo nhiều boundary lưu state → conversation 2+ hit được phần shared prefix ở turn 1. Phải A/B (hit có tính xác suất theo lịch schedule).

---

## 2. Phân rã điểm 58.35 và đòn bẩy

- s_ttft(58ms) = 0.769; s_tpot(4ms) = 0.444 → ERS lý thuyết ≈ 60.7; thực tế 58.35.
- Hụt ≈ 1.0đ do **7 request fail** + ≈ 1.3đ do **TPOT_mean > TBT_median** (stall do chunked prefill chen giữa decode) và tail TTFT.
- **Đạo hàm điểm: 1ms TPOT ≈ 7.4 điểm; 10ms TTFT ≈ 2.2 điểm → TPOT là đòn bẩy chính (×33/ms).**
- Sàn phần cứng decode: ~1.3GB weights FP8 / ~600GB/s ≈ 2.0-2.2ms/token → từ 4ms còn ~2ms overhead để cắt.
- TTFT 58ms đã sát sàn compute nếu prefill full 4k → TTFT chỉ giảm mạnh bằng prefix-hit, không phải kernel.

### Bảng mục tiêu (0 fail, mean=median):

| TTFT | TPOT cho ERS 70 | TPOT cho ERS 80 |
|---|---|---|
| 58ms (giữ nguyên) | **2.85ms** | 1.80ms |
| 40ms | 3.34ms | **2.22ms** |
| 30ms | 3.64ms | **2.47ms** |

→ Mốc 70: chỉ cần TPOT ~2.9ms. Mốc 80: bắt buộc CẢ TPOT 2.2-2.5ms VÀ TTFT 30-40ms.

---

## 3. Phản biện `phan_tich_01.txt` (đề xuất fork vLLM "FastPath")

**Đúng**: TPOT là đòn bẩy chính; hotspot đúng (norm+quant, silu+quant, ShortConv, QK-norm+RoPE); quy trình profile-trước-đoán-sau chuẩn.

**Sai / lỗi thời**:
1. Giả định "prefix cache = off" — sai với compose đang chấm; kernel ShortConv đề xuất điều kiện `prefix_cache_disabled` → không bao giờ chạy, hoặc phải tắt PC = tự sát trên trace mới.
2. **4/4 kernel đề xuất tự viết ĐÃ CÓ trong v0.22.1** (mục thứ 4 xác nhận 20/07, xem §10 — đọc source thật, không suy diễn): `fused_add_rmsnorm_fp8_quant` = pass `fuse_norm_quant` (hỗ trợ dynamic per-token qua op `rms_norm_dynamic_per_token_quant`); `qk_norm_rope_pack` = `enable_qk_norm_rope_fusion`; SiluMul+quant = `fuse_act_quant` (nhưng chỉ static-scale → không áp dụng cho online dynamic FP8); **ShortConv decode kernel APC/align-aware = `causal_conv1d_update` (`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:751-1068`), đã specialize K=3 qua `tl.constexpr`, đã hỗ trợ align-PC native qua `IS_APC_ENABLED`**. Mặc định O2 + Inductor cũng đã codegen-fuse các chuỗi còn lại.
3. Số liệu lỗi thời (330 req, TTFT 70ms), bỏ qua 7 fail và bản cập nhật đề 18/07 (max-model-len!).
4. Fork chỉ còn giá trị cho đúng 1 việc: ShortConv decode kernel K=3 **tương thích align-PC** — trần lợi ích ~0.2-0.3ms TPOT ≈ +1.5-2đ. Là việc nấc 2, không phải "con đường duy nhất lên 70".
5. Đề bài mục 3 cho phép tường minh "Viết custom CUDA/Triton kernels" → fork trung thực hợp lệ; rủi ro thật là effort + bug, không phải pháp lý.

---

## 4. PLAN THỰC HIỆN STEP-BY-STEP

> **Trạng thái triển khai (20/07)**: đã viết code cho Bước 0 (harness) và Bước 1-3 (compose
> variants), **CHƯA CHẠY THỬ trên GPU thật** — máy dev không có nvidia runtime (Darwin/arm64,
> không GPU). Công thức tính điểm trong harness đã tự kiểm chứng khớp §2 (`--selftest`).
> Việc còn lại (mục 4 Bước 0, gate Bước 1-3, Nsight Bước 5) bắt buộc chạy trên máy có GPU/MIG.

### Bước 0 — Hạ tầng đo (P0, làm trước mọi thứ, ~1 ngày)
1. ✅ **ĐÃ XONG (19/07)**: spec workload mới tải về tại `grading-workload-spec.json`: S=1000, P=1000, U=150/turn, output pinned 300, 70 conv × 6 turn, Poisson seed 42. Max context = 4700 token (xem §8).
2. ✅ **ĐÃ VIẾT (20/07)**: `bench/replay_trace.py` — sinh workload **chính xác theo spec** qua tokenizer thật (token-exact, không xấp xỉ ký tự), Poisson arrival (`--conv-arrival-mean-s`, `--think-s` là tham số có thể hiệu chỉnh — spec không cho 2 số này, xem §7 mục 7), SSE streaming, đo TTFT/TPOT_mean per-request (đúng công thức chấm — TPOT **mean**, không phải median), tính ERS clamp² (công thức đã tự kiểm chứng: `python3 bench/replay_trace.py --selftest` → khớp §2), xuất p95 TTFT (tie-break) và tách TTFT turn-1 vs turn-2-6. **CHƯA CHẠY THẬT** (cần `pip install -r bench/requirements.txt` + endpoint vLLM sống).
3. Dựng môi trường local giới hạn tài nguyên như máy chấm: `cpus: 3, mem_limit: 8g` (thuê H200 MIG 1g.18gb nếu có; không có thì GPU nhỏ + hệ số hiệu chỉnh theo công thức §9.1: floor_TPOT ≈ weight_bytes / BW_instance). `bench/run_variant.sh` tự động hoá up→healthcheck→replay→down cho 1 compose file.
4. Đo baseline: `./bench/run_variant.sh docker-compose.yml --tokenizer /model --repeats 3 --out baseline.json` → khớp số online (58±2) thì harness đáng tin. **PENDING — cần GPU thật.**

### Bước 1 — Compose v2 "an toàn" (nộp sớm, kỳ vọng 60-63)
✅ **ĐÃ TẠO (20/07)**: `phase_1/docker-compose.v2.yml`. Thay đổi so với bản 58.35: `max-model-len=16384` (đủ 3.5× so max context 4700 của spec mới), `max-num-seqs=16`, thêm env tắt noise. **KHÔNG** thêm `--disable-log-requests` (đã bị xóa — chết server).

```yaml
services:
  model:
    image: vllm/vllm-openai:v0.22.1   # hoặc image tự build FROM đúng tag
    entrypoint: [python3, -m, vllm.entrypoints.openai.api_server]
    command:
      - --model=/model
      - --served-model-name=LFM2.5-1.2B-Instruct
      - --host=0.0.0.0
      - --port=8000
      - --max-model-len=16384
      - --gpu-memory-utilization=0.95
      - --tensor-parallel-size=1
      - --max-num-seqs=16
      - --max-num-batched-tokens=4096
      - --enable-chunked-prefill
      - --enable-prefix-caching
      - --mamba-cache-mode=align
      - --quantization=fp8
    environment:
      - VLLM_LOGGING_LEVEL=WARNING
      - VLLM_NO_USAGE_STATS=1
      - VLLM_DO_NOT_TRACK=1
      - HF_HUB_OFFLINE=1
    ports: ["8000:8000"]
    shm_size: "2g"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Gate trước khi nộp: boot local OK, replay ×3 → 100% HTTP 200, ERS ≥ bản cũ, cold-start < healthcheck timeout. **PENDING — cần GPU thật.**

### Bước 2 — Tấn công TPOT bằng fusion (không fork; kỳ vọng 63-68)
✅ **Compose sẵn (20/07)** tại `phase_1/variants/`: `docker-compose.e1_fuse_norm_quant.yml`, `docker-compose.e2_fuse_qknorm_rope.yml`, `docker-compose.e2b_cudagraph_dense.yml` (sinh bởi `bench/gen_variants.py`, JSON `--compilation-config` đã xác nhận qua `docker compose config` không bị YAML nuốt mất `{`/`"`). A/B trên harness, mỗi biến thể chạy ≥3 lần lấy trung vị TPOT_mean:
- **E1**: Bước 1 + `--compilation-config={"custom_ops":["+rms_norm","+quant_fp8"]}` → ép dùng kernel CUDA fused `rms_norm_dynamic_per_token_quant` (pass `fuse_norm_quant` tự bật ở O2) thay vì Inductor codegen. ~32 vị trí fusion/forward.
- **E2**: E1 + `"pass_config":{"enable_qk_norm_rope_fusion":true}` (6 attention layer).
- **E2b**: thêm `cudagraph_capture_sizes` dày ở dải 1-16 (concurrency thực 5-8, tránh padding batch lẻ); kiểm tra `--performance-mode=interactivity` có được expose CLI không.
- Lưu ý: KHÔNG dùng `+silu_and_mul` với online dynamic FP8 (pass act_quant chỉ hỗ trợ static-scale → custom op không fusion sẽ chậm hơn codegen).
- Gate mỗi biến thể: output greedy khớp bản không-fusion trên 200 prompt cố định; cold-start đo lại (compile lâu hơn).

### Bước 3 — Tấn công TTFT: chunk tuning + turn-1 shared prefix (NÂNG ƯU TIÊN — xem §8.3, §9.2)
✅ **Compose sẵn (20/07)** tại `phase_1/variants/`: `docker-compose.e3_chunk_{2048,1024,992,512}.yml` (4096 = baseline `docker-compose.v2.yml`, không sinh trùng) và `docker-compose.e4_kv_fp8.yml`.
- **E3**: quét `max-num-batched-tokens` **{4096, 2048, 1024, 992, 512}** trên workload theo spec mới. Hai hiệu ứng cùng lúc:
  - (a) Chunk nhỏ → step ngắn → giảm head-of-line blocking (nghi phạm chính khiến TTFT p50 = 58ms dù prefill hit chỉ ~150-180 token — turn-1 prefill 2150 tok chiếm trọn step ~30-40ms chặn first-token của request khác) + stall decode ngắn hơn → TPOT_mean đẹp hơn.
  - (b) **992 là giá trị đặc biệt**: bội của block 16 và ≤ S=1000 → chunk boundary đầu tiên (992) nằm TRONG shared prefix → mamba state được lưu tại vị trí mà 992 token đầu giống hệt mọi conversation → turn-1 của conversation 2+ hit được 992/2150 token. Với boundary 1024 (chunk 1024) thì KHÔNG hit được: block chứa token 1000-1023 đã lẫn per-conv prefix → hash khác nhau.
  - Đo tách riêng TTFT turn-1 / turn-2-6 và TPOT_mean; chọn cấu hình theo tổng ERS.
- **E4** (tùy chọn): `--kv-cache-dtype=fp8_e4m3` — hợp lệ với hybrid+align về code (FA3/SM90), nhưng KV chỉ 12KB/token → lợi ích nhỏ (~0.1-0.25ms TPOT), và `calculate_kv_scales` bị force-disable cho hybrid (scale=1.0) → rủi ro accuracy. Gate: boot OK + GPQA subset local delta < 5đ. Chỉ giữ nếu TPOT cải thiện đo được.

### Bước 4 — Nộp và đọc leaderboard (meta-strategy)
1. Nộp Bước 1 ngay (bảo hiểm max-model-len trước lần chấm bằng trace mới; tie-break ưu tiên bài nộp sớm).
2. Nộp bản thắng của Bước 2/3 sau khi qua gate.
3. So điểm online: hiệu số các bản tiết lộ trace chấm là cũ hay mới, fusion ăn bao nhiêu thật.
4. Quản lý quota 5 submission hậu kiểm GPQA: chỉ đưa vào danh sách các bản đã chạy GPQA subset local (lm_eval qua endpoint, delta < 5đ so BF16).

### Bước 5 — Nấc 2: 70 → 75-80 (chỉ sau khi Bước 1-4 đo đạc xong) — **THU HẸP SAU §10 (20/07)**
> ⚠️ Mục 2 dưới đây đã bị thay thế bởi phát hiện §10: kernel "ShortConv decode K=3 align-PC" **đã có sẵn** trong v0.22.1 (`causal_conv1d_update`), không phải việc cần viết mới. Xem §10.4 cho danh sách việc đã cập nhật.
1. **Profile Nsight** trên MiG thật với config champion mới: top kernel theo thời gian decode, CUDA gap, launches/token. **Câu hỏi cụ thể cần trả lời (§10.3)**: dòng `Bx_d = (B_d * x_d).contiguous()` (`short_conv.py:193`) có gây copy kernel tốn thời gian đáng kể không?
2. ~~Nếu ShortConv > 15% decode time → fork v0.22.1, viết đúng 1 kernel: ShortConv decode K=3...~~ **THAY BẰNG**: nếu (và chỉ nếu) Nsight xác nhận `.contiguous()`/2 gate elementwise ở bước 3+5 (§10.2) tốn đáng kể → fork, viết kernel **fusion hẹp** gộp gate B*x + `causal_conv1d_update` + gate C*y thành 1 Triton kernel, dựa trên `_causal_conv1d_update_kernel` thật làm nền (không viết lại từ đầu) → kỳ vọng hạ còn **+0.2-0.5đ** (không phải +1.5-2đ, vì phần compute nặng nhất — chính conv kernel — đã tối ưu sẵn).
3. Cân nhắc ngram speculative decoding CHỈ nếu prefix miss (trái kỳ vọng) — nhớ ràng buộc: spec decode bị disable kèm align mode (PR #30877) → xung đột trực tiếp với Phương án B; và issue #39273 (output hỏng thầm lặng với hybrid) vẫn open → gate bit-exact bắt buộc.
4. Mục tiêu cuối: TPOT 2.2-2.6ms + TTFT 25-40ms = 76-82 theo bảng mục 2. **Độ tin cậy giảm sau §10**: phần lớn khoảng cách còn lại phải đến từ Bước 2/3 (đã có compose sẵn, xem §4), không phải Bước 5 — trừ phi Nsight lộ ra bất ngờ khác ngoài ShortConv (ví dụ ở attention layer hoặc norm/residual overhead).

---

## 5. Ước lượng quỹ đạo điểm

| Mốc | Hành động | ERS kỳ vọng |
|---|---|---|
| Hiện tại | compose 58.35 | 58.35 |
| Bước 1 | max-model-len 16384 + seqs 16 + env (cứu fail + tail) | 59-61 |
| Bước 3 | chunk tuning {992/1024} → TTFT p50 58→25-35ms | 62-66 |
| Bước 2 | fusion custom_ops (TPOT 4→3.2-3.5ms) | 66-71 |
| Bước 5 | ShortConv kernel + tối ưu sâu (TPOT ~2.5-2.8ms, TTFT ~25-35ms) | 74-80 |

(Bước 2 và 3 độc lập, có thể đảo thứ tự; bảng cộng dồn theo hướng làm cả hai.)

**Cập nhật độ tin cậy sau §9**: chunk=992 (Bước 3/E3) không còn là "thử nghiệm tùy chọn" mà là **điều kiện cần** để vào dải TTFT 25-40ms của mốc 80đ — vì trên slice 14 SM, floor compute của turn-1 (2150 tok, không hit) đã ở bậc ~55-65ms (§9.2), gần bằng chính TTFT p50=58ms quan sát được. Không cắt được số token turn-1 phải prefill (bằng cách hit một phần shared prefix tại boundary 992) thì không có cách nào đưa turn-1 xuống dưới ~50ms chỉ bằng lịch schedule hay fusion.

## 6. Danh sách KHÔNG-LÀM (giữ nguyên từ plan gốc, bổ sung)

- Không `--disable-log-requests` (đã xóa trong v0.22.1 → chết server).
- Không `pass_config.enable_fusion` (không tồn tại → pydantic reject → chết server).
- Không `+silu_and_mul` custom op với online dynamic FP8.
- Không nộp compose chưa boot thành công local — mọi bản nộp phải qua replay ×3, 100% HTTP 200.
- Không spec decode khi chưa qua bit-exact gate (xung đột align + issue #39273).
- Các mục anti-cheating trong plan gốc §5 giữ nguyên hiệu lực.

## 7. Việc chưa chắc chắn — cần đo, không đoán

1. Nguyên nhân đích xác 7 fail (replay local với 3 CPU + cold start để tái hiện).
2. Custom fused kernel vs Inductor codegen — cái nào nhanh hơn trên 16 SM (A/B E1).
3. Turn-1 hit rate thực dưới chunk 992 (E3, đọc /metrics prefix cache counters) — hit có tính xác suất theo lịch schedule dưới concurrency.
4. `--performance-mode` có được expose CLI trong v0.22.1 không.
5. ~~Thông số MiG (600GB/s, 16 SM) là ước lượng~~ **ĐÃ XÁC NHẬN qua NVIDIA MIG User Guide (§9, 20/07)**: 1g.18gb = 14 SM (1/7 compute-slice của 132 SM) + 600GB/s (1/8 memory-slice của 4.8TB/s). Còn lại cần đo thật: **hiệu suất thực tế** (không phải TFLOPS lý thuyết) của kernel prefill/decode hybrid trên slice này — §9.2 chỉ là ước lượng bậc độ lớn.
8. Máy chấm có bật **Confidential Computing (TEE per-MIG-instance)** — tính năng mới của Hopper — hay không? Nếu bật, đường mã hóa bộ nhớ có thể kéo băng thông thực đo xuống dưới 600GB/s lý thuyết. Chưa có cách kiểm chứng ngoài đo trực tiếp trên máy chấm hoặc hỏi ban tổ chức.
6. TTFT p50=58ms do head-of-line blocking hay do nguyên nhân khác (template mismatch làm giảm hit?) — replay theo spec mới sẽ trả lời.
7. Nhịp Poisson (rate/tổng thời lượng) không có trong spec — ước từ trace cũ ~303s; concurrency ước 6-9 khi output 300 tok.

## 8. CẬP NHẬT 19/07 — spec workload mới (`grading-workload-spec.json`)

Spec chính thức: 70 conv × 6 turn = 420 req; S (shared system prefix) = **1000** tok; P (per-conv prefix) = **1000** tok; U (user/turn) = **150** tok; output **pinned 300** tok; Poisson seed 42.

### 8.1. Hình dạng context (thay thế mọi ước lượng cũ)

| Turn | Input (tok) | Context sau turn |
|---|---|---|
| 1 | 2150 (=S+P+U) | 2450 |
| 2 | 2600 | 2900 |
| 3 | 3050 | 3350 |
| 4 | 3500 | 3800 |
| 5 | 3950 | 4250 |
| 6 | 4400 | **4700 = MAX** |

Công thức: input(t) = 2150 + (t−1)×450; mỗi turn chỉ thêm 450 tok mới (150 user + 300 output đã cache từ decode).

### 8.2. Hệ quả lên plan (điểm nào đổi, điểm nào giữ)

1. **Gỡ bỏ rủi ro max-model-len**: max context 4700 ≪ 8192 → bản 58.35 KHÔNG có rủi ro tràn context; 7 fail chắc chắn không phải do context. 32768 hết "bắt buộc" → dùng **16384** làm bảo hiểm miễn phí (tokenizer/template lệch vài trăm token vẫn dư). Tính khẩn cấp của việc nộp Bước 1 giảm — giờ nộp khi tiện, không cần nộp gấp.
2. **Xác suất cao lần chấm 58.35 ĐÃ dùng workload này** (portal mô tả "grading workload"). Khi đó TTFT p50 = 58ms là con số ĐÁNG NGỜ: turn 2-6 (83% request) chỉ cần prefill ~150-180 token (U + template glue) ≈ vài ms compute → 58ms còn lại phải là **queueing/head-of-line blocking** (turn-1 prefill 2150 tok chiếm trọn step, chunk 4096 không chẻ) — củng cố mạnh cho E3 chunk nhỏ.
3. **Con số vàng cho E3: max-num-batched-tokens = 992** (bội 16, ≤ S=1000): boundary chunk đầu nằm trong shared prefix → mamba state được lưu ở vị trí mà mọi conversation giống hệt nhau → turn-1 conv 2+ hit 992 tok, prefill còn 1158 tok (≈ nửa). Boundary 1024 KHÔNG ăn (block 1000-1023 lẫn per-conv token → hash khác).
4. **Bộ nhớ cache đủ chứa TOÀN BỘ 70 conversation**: ~80MB/conv (KV 6 attn layer + mamba state 10 conv layer, 4700 tok) × 70 ≈ **5.6GB** < pool KV ~15GB → không eviction, hit rate turn 2-6 kỳ vọng ~100%. `gpu-memory-utilization=0.95` giữ nguyên là đúng.
5. **Output pinned 300** (không phải ≤200): TPOT chia cho 300 token → mỗi stall prefill amortize tốt hơn; thời lượng request ~1.3-1.5s → concurrency trung bình ~6-9 → `max-num-seqs=16` vẫn đúng. Harness phải set `max_tokens=300` + `ignore_eos=true` mới mô phỏng đúng grader.
6. **Prefill tổng giảm mạnh** (chỉ turn-1 nặng 2150, còn lại ~150) → GPU gần như thuần decode → đòn bẩy TPOT (fusion, Bước 2) càng quan trọng; đồng thời trần TTFT thấp cho **turn-2-6**: nếu gỡ được blocking, TTFT của nhóm này (83% request) có thể về 15-25ms (s_ttft ≈ 0.93-0.95). **Lưu ý (§9)**: con số 15-25ms KHÔNG áp dụng cho turn-1 (17% request) — turn-1 bị chặn bởi trần compute ~55-65ms của slice 14-SM (§9.2), không phải bởi blocking. p50 tổng thể vẫn có thể về 15-25ms (median rơi vào nhóm đa số turn-2-6), nhưng **p95 (tie-break) sẽ bị turn-1 kéo lên gần trần compute** trừ khi E3 (chunk=992) cắt được số token phải prefill ở turn-1.

### 8.3. Quỹ đạo điểm tính lại theo spec (giả định 58.35 đã trên workload này)

- Gỡ blocking bằng chunk nhỏ: TTFT 58 → 25-35ms = **+3.5-5đ** → ~62-66.
- Fusion TPOT 4 → 3.2-3.5ms = **+4-6đ** → ~66-71. **Mốc 70 khả thi KHÔNG cần fork.**
- Nấc 2 (ShortConv kernel K=3 align-compatible, TPOT → 2.5-2.8ms) + TTFT ~25ms = **74-80**.
- Kiểm tra chéo bảng mục 2: TTFT 30ms cần TPOT 3.64 cho mốc 70 (dễ) và 2.47 cho mốc 80 (cần nấc 2 thành công + sát sàn BW 2.0-2.2ms).

---

## 9. CẬP NHẬT 20/07 — Xác nhận thông số MIG H200 qua tài liệu kiến trúc Hopper chính thức

Đối chiếu 2 con số mà §7 mục 5 (bản cũ) đánh dấu "ước lượng — đo thật khi có máy" với NVIDIA Hopper Architecture In-Depth và NVIDIA Multi-Instance GPU User Guide.

### 9.1. Cơ chế MIG: 8 memory-slice ≠ 7 compute-slice

MIG chia GPU theo **hai lưới độc lập**, không tỷ lệ thuận với nhau:
- **Bộ nhớ**: chia đều **8 memory-slice** — mỗi slice = 1/8 dung lượng VÀ 1/8 băng thông (có memory controller + L2 cache riêng, cách ly QoS phần cứng).
- **Compute**: chia **7 compute-slice** theo GPC — nhưng do die đầy đủ GH100 có 144 SM mà chỉ 132 được kích hoạt (yield), phần dư bị phân bổ không đều → mỗi 1g-slice thực tế chỉ có **14 SM** (không phải 132/7≈18.9, càng không phải 16 SM đã đoán), xác nhận qua `nvidia-smi mig -lgip` công khai cho cả H100 và H200 (cùng die GH100, cùng 132 SM active).

| Thông số | Full H200 SXM | 1 instance MIG `1g.18gb` | Tỷ lệ |
|---|---|---|---|
| SM | 132 | **14** | 10.6% (không phải 1/7=14.3%) |
| Bộ nhớ | 141 GB | 18 GB | 12.5% (đúng 1/8) |
| Băng thông | 4.8 TB/s | **600 GB/s** | đúng 1/8 |
| FP8 dense TFLOPS (suy ra) | ~1979 | **~210** (14/132 × 1979) | 10.6% |

→ Con số **600GB/s trong plan gốc đoán đúng** (khớp cơ chế 1/8 memory-slice). Con số **16 SM là sai, sửa thành 14 SM** (đã sửa tại §1 và §7).

### 9.2. Hệ quả: turn-1 có trần compute riêng, độc lập với việc gỡ head-of-line blocking

Ước lượng bậc độ lớn (KHÔNG phải đo thật — cần Nsight, xem Bước 5): FLOPs prefill ≈ 2 × params_active × tokens. Với LFM2.5-1.2B, turn-1 (2150 tok, không hit): 2×1.2e9×2150 ≈ 5.2 TFLOP. Ở hiệu suất thực tế điển hình cho batch nhỏ/seq ngắn trên tensor core (~20-40% của 210 TFLOPS đỉnh, tức 40-85 TFLOPS hiệu dụng) → **thời gian prefill thuần túy ≈ 60-130ms**, cùng bậc độ lớn với TTFT p50=58ms quan sát được trên toàn bộ tập request.

Vì hybrid model có 10/16 layer là ShortConv **BF16** (không qua tensor core FP8, khả năng hiệu suất thấp hơn nữa nếu convolution không map tốt lên tensor core), con số 60-130ms nhiều khả năng là **cận dưới lạc quan**, không phải cận trên.

Ý nghĩa cho plan:
1. **Diễn giải TTFT p50=58ms không đổi** (§1 dòng "prefix cache đang hoạt động" vẫn đúng): turn-2-6 (83%, ~150-180 tok) có floor compute chỉ ~4-9ms theo cùng công thức → không giải thích được 58ms bằng compute riêng của chúng, vẫn cần queueing/HOL blocking từ turn-1 để giải thích phần còn lại.
2. **Nhưng turn-1 (17%) có sàn riêng ~55-65ms+ mà KHÔNG scheduling nào (max-num-seqs, chunk lớn hơn 992, fusion Bước 2) gỡ được** — vì đây là giới hạn vật lý của 14 SM, không phải hàng đợi. Chỉ có cách **giảm số token thực sự phải prefill** mới hạ được trần này → củng cố E3/chunk=992 (turn-1 hit 992/2150 ≈ 46% → prefill còn ~1158 tok → trần ước tính còn ~30-45ms) là đòn bẩy DUY NHẤT cho trần turn-1, không phải một trong nhiều lựa chọn ngang hàng.
3. **p95 TTFT (tie-break, đã đưa vào harness bench/replay_trace.py)** sẽ bị chi phối bởi phân phối turn-1 nhiều hơn p50 (vì median rơi vào nhóm đa số turn-2-6 nhưng percentile cao bắt được đuôi turn-1) → khi so sánh các biến thể E3, ưu tiên đọc **TTFT turn-1 tách riêng + p95 tổng**, không chỉ TTFT p50 tổng như bảng mục tiêu §2 ngụ ý.
4. **Không suy ra ngược để chọn tham số** — đây là ước lượng bậc độ lớn để định hướng ưu tiên thí nghiệm, không phải số để tối ưu theo. Xác nhận thật cần Nsight Compute trên MIG instance thật (đã có trong Bước 5, không đổi thứ tự: vẫn làm sau khi Bước 1-4 đo xong).

### 9.3. Validate lựa chọn `--quantization=fp8` bằng Transformer Engine

Cơ chế "online per-token dynamic FP8" mà plan dùng (§1 dòng 1) **chính là Transformer Engine của Hopper** (chọn động giữa FP8/16-bit dựa trên thống kê tensor theo từng bước, không phải static scale cố định) — xác nhận đây là con đường FP8 "đúng kiến trúc" của Hopper, không phải một cách quantize tùy ý. Củng cố thêm lý do tại sao `fuse_act_quant` (static-scale) KHÔNG tương thích và plan đã đúng khi loại `+silu_and_mul` (§4 Bước 2, §6).

### 9.4. Việc còn lại cần đo (bổ sung §7)

Không giảm khối lượng công việc đo đạc — §9 chỉ thay các con số phần cứng "đoán" bằng "tính từ tài liệu chính thức", hiệu suất **thực tế** của kernel hybrid trên 14-SM slice vẫn hoàn toàn phải đo bằng Nsight (Bước 5), và câu hỏi Confidential Computing (mục 8, §7) vẫn mở.

---

## 10. CẬP NHẬT 20/07 (2) — Đọc source thật vLLM v0.22.1 cho ShortConv: Bước 5 mục 2 cần thu hẹp

Tải trực tiếp từ GitHub tag `v0.22.1` (`raw.githubusercontent.com/vllm-project/vllm/v0.22.1/...`), không suy diễn:
`vllm/model_executor/layers/mamba/short_conv.py` (254 dòng), `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` (1241 dòng), `vllm/model_executor/models/lfm2.py` (538 dòng).

### 10.1. Phát hiện chính: kernel decode mà Bước 5 mục 2 (bản trước) định viết THỰC RA ĐÃ CÓ

`ShortConv.forward_cuda` (`short_conv.py:106-209`) ở nhánh decode gọi `causal_conv1d_update` (`causal_conv1d.py:1071`), dùng Triton kernel `_causal_conv1d_update_kernel` (`causal_conv1d.py:751-1068`) đã:
- Specialize theo `KERNEL_WIDTH` qua `tl.constexpr` + `tl.static_range` (dòng 786, 979) → K=3 của LFM2 đã unroll lúc compile, không phải vòng lặp runtime chung chung.
- **Hỗ trợ APC (Automatic Prefix Caching)/align-mode NATIVE**: cờ `IS_APC_ENABLED = block_idx_last_scheduled_token is not None` (dòng 739, 1233) cùng tham số `initial_state_idx` — đúng cơ chế "trỏ vào cache-block chứa state ban đầu" mà Bước 5 mục 2 bản trước định tự viết ("tương thích align-PC, khác đề xuất phan_tich_01"). Không có khoảng trống ở đây — đã tồn tại.
- Xử lý cả continuous batching, varlen, và speculative decoding (`IS_SPEC_DECODING`, dòng 838-856) trong cùng 1 kernel.

→ Tiền đề "viết 1 kernel ShortConv decode K=3 align-PC" **lỗi thời theo đúng kiểu mà §3 đã vạch ra cho `phan_tich_01.txt`** — chỉ khác lần này lỗi nằm trong chính plan_v2 (kế thừa từ đề xuất cũ mà không kiểm chứng lại). Bài học áp dụng chung: đọc source trước khi lên kế hoạch viết kernel, kể cả cho các mục đã có sẵn trong chính plan này.

### 10.2. Cơ hội thật còn lại (thu hẹp, không phải rewrite)

Đường decode trong `Lfm2ShortConvDecoderLayer.forward` (`lfm2.py:277-295`) + `ShortConv.forward_cuda` (`short_conv.py:133-209`), mỗi layer/mỗi bước decode:

1. `operator_norm` (fused add+RMSNorm) — 1 kernel
2. `in_proj` (tách B, C, x) — 1 GEMM
3. `Bx_d = (B_d * x_d).contiguous()` (`short_conv.py:193`) — 1 kernel elementwise **+ khả năng 1 copy riêng nếu kết quả B*x không contiguous sẵn** (đáng nghi nhất — cần Nsight xác nhận, không suy đoán thêm)
4. `causal_conv1d_update` — 1 Triton kernel (đã tối ưu, xem §10.1)
5. `y = C_d * Bx` (`short_conv.py:202`) — 1 kernel elementwise
6. `out_proj` — 1 GEMM
7. `ffn_norm` (fused add+RMSNorm) — 1 kernel
8. `feed_forward` (Lfm2MLP: gate/up GEMM + silu_and_mul + down GEMM) — 3 kernel

≈ 9-10 kernel launch/layer × 10 ShortConv layer ≈ 90-100 launch; cộng 6 attention layer (~10-12 launch/layer) ≈ 60-72 → **ước lượng 150-180 kernel launch/bước decode cho cả model** (để đối chiếu với Nsight thật ở Bước 5 mục 1, không phải số cuối cùng).

Cơ hội fusion THẬT còn lại cho ShortConv: gộp bước 3+4+5 (gate B*x → conv → gate C*y) thành **1 kernel Triton duy nhất** thay vì 3, bằng cách sửa `_causal_conv1d_update_kernel` (nhận B, C, x riêng, tính gate ngay trong kernel ở đầu/cuối) — tiết kiệm ~2 launch × 10 layer = 20 launch. Đây là việc **sửa kernel có sẵn**, không phải viết mới từ đầu.

### 10.3. Đánh giá lại kỳ vọng điểm — hạ, không huỷ

Nếu bước decode thuần đã được CUDA graph capture (nhiều khả năng — fact "CUDA graphs mặc định FULL_AND_PIECEWISE" đã ghi trong `ai-race-2026-plan.md`), overhead launch phía host gần như bị ẩn; phần còn lại là overhead cố định phía GPU của kernel nhỏ (~1-3µs/kernel cho tensor batch≤16×dim2048). Cắt 20 launch ước tính tiết kiệm **hàng chục µs**, không phải 0.2-0.3ms như bản trước kỳ vọng (≈+1.5-2đ) — **trừ phi Nsight lộ ra `.contiguous()` ở bước 3 đang gây copy thật sự tốn kém** (khả dĩ nhất trong các giả thuyết còn lại, vì đó là chỗ duy nhất trong toàn đường decode có dấu hiệu chưa được viết tối ưu).

→ Bước 5 mục 1 (Nsight) **không đổi vị trí, càng bắt buộc hơn** — nhưng đổi câu hỏi: không còn là "ShortConv chiếm bao nhiêu % decode time" để QUYẾT ĐỊNH có viết kernel hay không (mơ hồ), mà là "`.contiguous()` ở `short_conv.py:193` có tốn đáng kể không" (cụ thể, kiểm chứng được, nhị phân).

### 10.4. Việc cần làm lại ở Bước 5 (đồng bộ với §4 Bước 5 đã sửa)

1. Nsight profile (không đổi vị trí) — trả lời câu hỏi cụ thể ở §10.3.
2. NẾU `.contiguous()`/2 gate elementwise tốn đáng kể → fork, viết kernel fusion hẹp (gate+conv+gate, dựa trên `_causal_conv1d_update_kernel` thật) → kỳ vọng **+0.2-0.5đ** (hạ từ +1.5-2đ). **Đã viết trước (20/07), đảo thứ tự có chủ đích — quyết định người dùng, chấp nhận rủi ro công sức bỏ đi nếu Nsight sau này cho thấy không đáng — xem §11.**
3. Nsight vẫn là gate bắt buộc trước khi DÙNG kernel đã viết ở mục 2 cho bản nộp — chưa chạy Nsight không có nghĩa được bỏ qua bước đo, chỉ là thứ tự viết code đã đổi.
4. Hệ quả: mục tiêu 76-82đ ở §4 Bước 5 mục 4 phải đến chủ yếu từ Bước 2/3, không còn có thể trông cậy vào một khoản +1.5-2đ chắc chắn từ ShortConv kernel như bản trước giả định.

---

## 11. CẬP NHẬT 20/07 (3) — Kernel fusion hẹp ShortConv: ĐÃ VIẾT, CHƯA CHẠY THỬ

Theo quyết định người dùng ở §10.4 mục 2 (đảo thứ tự: viết kernel trước, đo Nsight sau, chấp nhận rủi ro công sức bỏ đi). File tại `phase_1/fork/`:

| File | Nội dung |
|---|---|
| `short_conv_fused.py` | Kernel Triton `_short_conv_gated_update_kernel` + wrapper `causal_conv1d_gated_update()` — gộp gate B*x → conv → gate C*y thành 1 launch |
| `patch_short_conv.py` | Monkeypatch `ShortConv.forward_cuda`: nhánh decode dùng kernel fused, nhánh prefill giữ nguyên văn gốc |
| `sitecustomize.py` | Cơ chế nạp patch KHÔNG cần đổi entrypoint (Python `site` module tự import file này nếu nằm trên `PYTHONPATH`) — fail-open nếu patch lỗi (chạy tiếp bản gốc, không crash container) |
| `test_fused_short_conv.py` | Gate correctness bắt buộc: so output + conv_state với oracle là `causal_conv1d_update` THẬT của vllm, nhiều batch/seed/cache-layout |
| `Dockerfile` | Build FROM `vllm/vllm-openai:v0.22.1`, chỉ COPY thêm `/patches`, không đổi entrypoint |
| `docker-compose.step5_fused_shortconv.yml` | Compose Bước 5, thêm `PYTHONPATH=/patches`, các flag khác giống hệt `docker-compose.v2.yml` |

### 11.1. Cách kernel được viết (giảm rủi ro tối đa có thể, không chạy được)

Toàn bộ logic addressing/mask/rolling-window COPY gần nguyên văn từ `_causal_conv1d_update_kernel` thật (`causal_conv1d.py:751-1068`, tag v0.22.1) — chỉ sửa 3 điểm gọi là "FUSION POINT" trong code: (1) load B và x riêng rồi nhân tại chỗ thay vì nhận Bx đã nhân sẵn, khi build lại `new_conv_state`; (2) tương tự cho token hiện tại trong vòng lặp accumulate; (3) nhân kết quả conv với C ngay trước khi store, thay vì nhân C ở ngoài kernel. Đồng thời **bỏ có chủ đích** các nhánh `IS_VARLEN`/`IS_APC_ENABLED`/`IS_SPEC_DECODING` của kernel gốc, vì đọc lại đúng call-site thật trong `short_conv.py:192-201` xác nhận **LFM2 KHÔNG dùng các nhánh đó khi decode** (không truyền `query_start_loc`, không truyền `block_idx_last_scheduled_token`/`initial_state_idx`, không spec decode) — bỏ bớt code chưa dùng làm giảm bề mặt lỗi, không phải cắt giảm tính đúng đắn.

**Sửa lại một nhận định sai ở §10.1**: câu "đã hỗ trợ APC/align-mode NATIVE" dễ gây hiểu lầm là LFM2 dùng đường APC pointer-indirection (`IS_APC_ENABLED`) của kernel — **thực ra call-site thật của LFM2 KHÔNG bật cờ này** (`block_idx_last_scheduled_token`/`initial_state_idx` không được truyền ở `short_conv.py:192-201`). Kernel gốc CÓ hỗ trợ APC (đúng), nhưng LFM2 tương thích với `mamba-cache-mode=align` qua một cơ chế khác — `state_indices_tensor_d` do scheduler/`ShortConvAttentionMetadata` tính sẵn trỏ đúng cache-line — không phải qua nhánh APC trong kernel. Kernel fused kế thừa đúng hành vi thật (bỏ nhánh APC, dùng thẳng `conv_state_indices`), nên KHÔNG bị ảnh hưởng bởi sai sót diễn giải này, nhưng ghi lại đây để không lặp lại nhầm lẫn khi đọc §10 sau này.

### 11.2. RỦI RO — chưa qua bất kỳ gate nào, KHÔNG được dùng để nộp bài

- **Chưa chạy một dòng nào trên GPU thật** — môi trường viết code không có CUDA/triton hoạt động được. Chỉ `python3 -m py_compile` (cú pháp Python hợp lệ) đã được chạy, KHÔNG chứng minh kernel Triton đúng.
- **Bắt buộc** trước khi dùng cho bất kỳ compose nộp bài nào: `python3 phase_1/fork/test_fused_short_conv.py` trên máy GPU thật phải in `ALL PASS`. Bất kỳ FAIL nào → không dùng, sửa hoặc bỏ.
- Ngay cả khi qua correctness gate, vẫn cần đo TPOT trước/sau để biết có đáng (§10.3 ước lượng chỉ tiết kiệm hàng chục µs — có thể KHÔNG đo được khác biệt có ý nghĩa thống kê so với `docker-compose.v2.yml`).
- Nếu Nsight (khi chạy sau) cho thấy `.contiguous()` không tốn như giả thuyết ở §10.3, kernel này vẫn AN TOÀN để bỏ (không dùng), không lãng phí gì thêm ngoài thời gian đã viết — đúng rủi ro đã cảnh báo lúc hỏi ý kiến.
- Chưa test tương tác với `--compilation-config` (Bước 2, E1/E2/E2b) — monkeypatch thay `forward_cuda` có thể tương tác lạ với `torch.compile`/CUDA graph capture nếu dùng chung; nên A/B kernel này ĐỘC LẬP (trên nền `docker-compose.v2.yml`) trước khi cộng dồn với Bước 2.
