# Dockerfile for Ray Cluster Node
# Minimal setup as requested: Build NCCL, set paths, rely on base image
FROM rayproject/ray:2.53.0-py312-cu129-aarch64

USER root
ENV DEBIAN_FRONTEND=noninteractive

# 1. Install ONLY build tools needed for NCCL
# Also install 'uv' for fast dependency management
RUN apt-get update -qq && \
    apt-get install -y -qq build-essential git curl iproute2 && \
    curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /home/ray/.local/bin/uv /usr/local/bin/uv && \
    rm -rf /var/lib/apt/lists/*

# 2. Install Python dependencies using uv
COPY pyproject.toml uv.lock /home/ray/
RUN uv pip install --system torch triton

# 3. Build NCCL (Blackwell support)
WORKDIR /home/ray
RUN git clone -b v2.28.9-1 https://github.com/NVIDIA/nccl.git && \
    cd nccl && \
    make -j src.build NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121" && \
    rm -rf /home/ray/nccl/.git

# 4. Copy Startup Script
COPY run_node.sh /usr/local/bin/run_node.sh
RUN chmod +x /usr/local/bin/run_node.sh

# 5. Set Environment for NCCL
ENV NCCL_HOME=/home/ray/nccl/build
ENV LD_LIBRARY_PATH=$NCCL_HOME/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
ENV PATH=/usr/local/cuda/bin:$PATH

ENTRYPOINT ["/usr/local/bin/run_node.sh"]
