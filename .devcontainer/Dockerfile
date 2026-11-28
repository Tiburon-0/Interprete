# GPU environment for the Italian-to-English Transformer project.
# TensorFlow/Keras for the from-scratch models; PyTorch for the pretrained MarianMT model;
# a RAG layer (local embeddings, Chroma, PDF sources, Claude) with a Gradio demo.
# Tested on an RTX 3080 (Ampere, sm_86) and an RTX 5090 (Blackwell, sm_120).
#
# Build time depends on layer order: Docker reuses a cached layer only when that
# layer and every layer above it are unchanged. Editing comments never breaks the cache.

FROM tensorflow/tensorflow:latest-gpu-jupyter

# Graphviz is a system program, not a Python package. keras.utils.plot_model()
# needs it together with pydot (installed below).
RUN apt-get update \
 && apt-get install -y --no-install-recommends graphviz \
 && rm -rf /var/lib/apt/lists/*

# Step 1: PyTorch first, built for CUDA 12.8.
# cu128 has kernels for both GPUs. Older builds (e.g. cu126) install on a 5090 but
# fail at the first GPU operation. Installing torch before anything else stops
# packages that depend on it (ultralytics) from pulling a different build.
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch torchvision

# Step 2: every other package in one pip command.
# Separate installs overwrite each other's version choices (keras-hub once
# downgraded TensorFlow). One command lets pip resolve all constraints together.
# ultralytics isn't used by this project; it stays so the image matches the
# environment the project was developed and tested in.
# RAG and demo packages (last seven): sentence-transformers runs embeddings locally
# on the GPU (Anthropic has no embeddings model); chromadb stores and searches them;
# pypdf reads PDF sources (BSD-licensed); anthropic calls Claude, with the API key
# loaded from a git-ignored .env by python-dotenv; gradio and plotly build the demo.
RUN pip install --no-cache-dir --upgrade \
      "tensorflow[and-cuda]" \
      "jax[cuda12]" \
      keras-hub \
      keras-tuner \
      kagglehub \
      tokenizers \
      sentencepiece \
      tensorboard \
      pandas \
      scikit-learn \
      matplotlib \
      seaborn \
      pydot \
      regex \
      pyyaml \
      pillow \
      ultralytics \
      transformers \
      sacrebleu \
      sacremoses \
      sentence-transformers \
      chromadb \
      pypdf \
      anthropic \
      python-dotenv \
      gradio \
      plotly

WORKDIR /italian-english-transformer

# Step 3: libGL and GLib, required by opencv-python (installed by ultralytics).
# Placed after the pip steps so changing it doesn't force an ~8 GB re-download.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Step 4: point XLA at a newer ptxas. Required on the RTX 5090; harmless on the 3080.
# The base image's ptxas (CUDA 12.3) predates Blackwell. Simple GPU ops still work,
# but the first model.fit() fails with "Autotuner could not compile any configs".
# tensorflow[and-cuda] already installs a newer ptxas (CUDA 12.9); this tells XLA
# where to find it. The "could take 30 minutes" warning on the first epoch is
# expected: the one-time compile takes about 3 seconds.
ENV XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/lib/python3.11/dist-packages/nvidia/cuda_nvcc
