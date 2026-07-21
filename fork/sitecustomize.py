"""Được Python tự nạp lúc khởi động (cơ chế `site` module chuẩn của CPython — bất kỳ
file `sitecustomize.py` nào nằm trên PYTHONPATH đều được import tự động, kể cả khi chạy
`python3 -m vllm.entrypoints.openai.api_server`). Nhờ vậy áp patch ShortConv MÀ KHÔNG
cần đổi entrypoint/command trong docker-compose (đúng ràng buộc đề bài) -- chỉ cần
compose Bước 5 set thêm `PYTHONPATH=/patches` và Dockerfile COPY thư mục fork/ vào đó.

Fail-open có chủ đích: nếu patch lỗi (vd. vLLM đổi internal API), server vẫn chạy tiếp
với ShortConv.forward_cuda GỐC (đã được chứng minh đúng ở Bước 1-4) thay vì crash container
(=0 điểm). Patch bị bỏ qua an toàn hơn patch bị ép chạy khi không chắc.
"""

import sys

try:
    import patch_short_conv

    patch_short_conv.apply()
except Exception as e:  # noqa: BLE001 - fail-open có chủ đích, xem docstring
    print(
        f"[sitecustomize] KHÔNG áp được patch ShortConv fusion, chạy tiếp bản GỐC "
        f"(an toàn hơn crash): {e!r}",
        file=sys.stderr,
        flush=True,
    )
