# Bước 5 (plan_v2 §10/§11) -- fork ShortConv fusion kernel.
# Build FROM đúng tag gốc, KHÔNG đổi entrypoint (đúng ràng buộc đề bài) -- chỉ thêm
# thư mục patch vào image và set PYTHONPATH ở compose để sitecustomize.py tự nạp.
FROM vllm/vllm-openai:v0.22.1

COPY short_conv_fused.py patch_short_conv.py sitecustomize.py /patches/

# Không override ENTRYPOINT/CMD -- image gốc giữ nguyên, compose Bước 5 chỉ thêm
# PYTHONPATH=/patches vào environment để Python tự import sitecustomize.py lúc khởi động.
