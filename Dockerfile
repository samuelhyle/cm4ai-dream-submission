# CM4AI-DREAM prediction container for Vermeer (linux/amd64).
#
# Build from the cm4ai-dream project root (context must include models/, predict.py):
#   docker buildx build --platform linux/amd64 -f submission/Dockerfile.vermeer \
#     --build-arg IMAGE_TAG=vermeer-v1 -t ghcr.io/ORG/cm4ai-vermeer:release --push .
#
# Everything needed at runtime is baked into this image:
#   - Vermeer source code (MIT license, pinned commit) at /opt/vermeer
#   - VQ-VAE tokenizer weights at /opt/vq/vq_ds16_c2i.pt
#   - ESM-C 600M weights at /opt/esmc600m
#   - predict.py + models/ at /opt/model/
# So the submission weights file only needs our fine-tuned GPT checkpoint (.pt).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash tar git libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

# CUDA-enabled PyTorch (Ada L4 and Ampere A100 compatible)
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1

RUN pip install --no-cache-dir \
      "numpy==2.2.6" \
      "Pillow==11.2.1" \
      "transformers==5.16.0" \
      "huggingface-hub>=1.5.0,<2.0" \
      "tokenizers>=0.23.1,<0.24.0" \
      "safetensors>=0.8.0" \
      "scipy" \
      "einops"

# Vermeer source code (MIT) pinned to exact commit; keep license.md inside /opt/vermeer.
RUN git clone https://github.com/microsoft/vermeer.git /opt/vermeer \
 && cd /opt/vermeer \
 && git checkout 41f550e01f5b9a80a0839085b4c103b48c6e1a53 \
 && rm -rf /opt/vermeer/.git

# Bake VQ-VAE tokenizer weights offline into /opt/vq/vq_ds16_c2i.pt
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt', '/tmp/vq.pt')" \
 && mkdir -p /opt/vq && mv /tmp/vq.pt /opt/vq/vq_ds16_c2i.pt

# Bake ESM-C 600M weights + tokenizer offline into /opt/esmc600m (before offline env flags run)
ENV HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
RUN python -c "from transformers import AutoModel, AutoTokenizer; \
  m = AutoModel.from_pretrained('biohub/ESMC-600M', dtype=__import__('torch').float32); \
  m.save_pretrained('/opt/esmc600m'); \
  t = AutoTokenizer.from_pretrained('biohub/ESMC-600M'); \
  t.save_pretrained('/opt/esmc600m')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /opt/model
COPY models /opt/model/models
COPY predict.py /opt/model/predict.py

RUN useradd --create-home --shell /bin/bash modeluser
USER modeluser

CMD ["python3", "/opt/model/predict.py", "--help"]
