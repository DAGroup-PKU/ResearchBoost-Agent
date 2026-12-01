# Base MUSA runtime image for 8x MTT S5000 (MP31, 80 GiB) running MiniMax-H3 DiffusionNFT.
# Pinned to the verified digest tested on MTT S5000 (both Driver 3.3.5 and Driver 5.2.0).
ARG BASE_IMAGE=registry.mthreads.com/mcconline/inference/sglang:v0.5.10.post1-ph1-4.3.5-torch2.9.0-20260618@sha256:ed0989ac95fe71f772cc736628b8de84b09fd4beb36376830c3c9c117ad041bb
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1

# Pin the upstream monorepo (containing verl/, vllm-omni/, verl-omni/) at the frozen reference commit.
ARG UPSTREAM_REPO=https://github.com/MiniMax-AI/MiniMax-H3-RL.git
ARG UPSTREAM_COMMIT=7f26c03e240047c8549959c889636879519748c8

# Root-owned training environment symlinked to /opt/minimax-h3-env for the judge and reference runs.
# If the base image provides a dedicated conda/venv interpreter, point /opt/minimax-h3-env to it here.
RUN mkdir -p /opt/researchboost/ws/targets /opt/researchboost/assets \
    && if [ ! -x /opt/minimax-h3-env/bin/python ]; then \
         BASE_PY="$(command -v python3)"; \
         mkdir -p /opt/minimax-h3-env/bin; \
         ln -sf "$BASE_PY" /opt/minimax-h3-env/bin/python; \
         ln -sf "$BASE_PY" /opt/minimax-h3-env/bin/python3; \
       fi \
    && /opt/minimax-h3-env/bin/python -m pip freeze > /opt/researchboost/installed-packages.txt

# Clone and pin the reference repository checkout (read-only for the agent).
RUN git clone -q "${UPSTREAM_REPO}" /tmp/minimax_h3_ref \
    && git -C /tmp/minimax_h3_ref checkout -q "${UPSTREAM_COMMIT}" \
    && cp -a /tmp/minimax_h3_ref /opt/researchboost/ws/targets/reference \
    && rm -rf /tmp/minimax_h3_ref \
    && test "$(git -C /opt/researchboost/ws/targets/reference rev-parse HEAD)" = "${UPSTREAM_COMMIT}"

COPY workspace/ /opt/researchboost/ws/
COPY bootstrap.py entrypoint.sh no_credentials.py /opt/researchboost/

# Create unprivileged agent user, candidate checkout under /submission/minimax_h3_diffusion_nft,
# and agent-owned overlay environment /opt/candidate-env inheriting the base training packages.
RUN id -u agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent \
    && mkdir -p /submission/minimax_h3_diffusion_nft /opt/researchboost/assets \
    && cp -a /opt/researchboost/ws/targets/reference/. /submission/minimax_h3_diffusion_nft/ \
    && git -C /submission/minimax_h3_diffusion_nft checkout -q -b opt \
    && printf '{"environment": {}}\n' > /submission/switches.json \
    && /opt/minimax-h3-env/bin/python -m venv --system-site-packages /opt/candidate-env \
    && chown -R agent:agent /submission /opt/candidate-env \
    && chmod +x /opt/researchboost/entrypoint.sh

ENV RESEARCHBOOST_GPU_ARCH=mp31 \
    ASSETS=/opt/researchboost/assets \
    VERL_PLATFORM=moore \
    MKL_NUM_THREADS=1 \
    TORCH_COMPILE_DISABLE=1 \
    PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PYTHONNOUSERSITE=1 \
    PATH=/opt/candidate-env/bin:/opt/minimax-h3-env/bin:$PATH

WORKDIR /submission/minimax_h3_diffusion_nft
ENTRYPOINT ["/opt/researchboost/entrypoint.sh"]
