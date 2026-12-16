# Base image: PyTorch 2.8.0 + CUDA 12.8 + cuDNN 9 (devel: includes nvcc & headers for custom CUDA/Triton extensions).
# Override BASE_IMAGE via --extra-docker-compose if pulling through a mirror or preloaded local tag.
ARG BASE_IMAGE=docker.m.daocloud.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1

ARG PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
ARG GITHUB_MIRROR=https://github.com
ARG NPM_REGISTRY=https://registry.npmmirror.com
ARG INSTALL_CODEX_CLI=1
ARG CODEX_VERSION=0.174.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates util-linux procps build-essential pkg-config \
    python3 python3-venv libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Pre-install Node.js 22 (optional, for Harbor's Codex agent CLI so startup doesn't spend minutes installing nvm).
RUN if [ "$INSTALL_CODEX_CLI" = "1" ]; then \
      curl -fsSL --retry 5 https://npmmirror.com/mirrors/node/v22.14.0/node-v22.14.0-linux-x64.tar.xz -o /tmp/node.tar.xz \
      && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 \
      && rm -f /tmp/node.tar.xz \
      && npm config set registry "$NPM_REGISTRY" \
      && npm install -g "@openai/codex@${CODEX_VERSION}" \
      && rm -rf /root/.npm \
      && codex --version; \
    fi

# Keep this layer identical to dancegrpo_wan so shared hosts reuse the cached PyTorch/pip layer.
COPY constraints.txt /opt/researchboost/constraints.txt
RUN ln -sfn /opt/conda /opt/dancegrpo-env \
    && /opt/dancegrpo-env/bin/pip install --no-cache-dir --prefer-binary \
        ${PIP_INDEX_URL:+-i "$PIP_INDEX_URL"} \
        -r /opt/researchboost/constraints.txt \
    && /opt/dancegrpo-env/bin/python -c "import torch, diffusers, transformers, peft, accelerate, safetensors, einops, scipy; \
        print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'diffusers:', diffusers.__version__, 'transformers:', transformers.__version__, 'peft:', peft.__version__)" \
    && /opt/dancegrpo-env/bin/pip freeze > /opt/researchboost/installed-packages.txt

# Frozen training & judge environment (/opt/lingbot-env): symlink to /opt/conda, root-owned and read-only to agent.
RUN ln -sfn /opt/conda /opt/lingbot-env && rm -f /opt/dancegrpo-env

# Clone exact upstream modelscope/DiffSynth-Studio at pinned commit 040ba98b3769726bb0df9f6ad253b901b9362af8
# (uses bundled git tarball when present for reliable offline builds, else fetches from GITHUB_MIRROR),
# then apply one clean, documented reference baseline commit (2-GPU LingBot-Video-MoE-30B-A3B LoRA sft:train).
ARG DIFFSYNTH_COMMIT=040ba98b3769726bb0df9f6ad253b901b9362af8
COPY upstream/ /tmp/upstream/
RUN mkdir -p /opt/researchboost/ws/targets \
    && if [ -f "/tmp/upstream/diffsynth-${DIFFSYNTH_COMMIT}.tar.gz" ]; then \
         mkdir -p /opt/researchboost/ws/targets/reference \
         && tar --no-same-owner --warning=no-unknown-keyword -xzf "/tmp/upstream/diffsynth-${DIFFSYNTH_COMMIT}.tar.gz" -C /opt/researchboost/ws/targets/reference \
         && chown -R root:root /opt/researchboost/ws/targets/reference \
         && (git -C /opt/researchboost/ws/targets/reference remote remove origin 2>/dev/null || true); \
       else \
         git init -q /opt/researchboost/ws/targets/reference \
         && git -C /opt/researchboost/ws/targets/reference fetch -q --depth 1 "${GITHUB_MIRROR}/modelscope/DiffSynth-Studio.git" "${DIFFSYNTH_COMMIT}" \
         && git -C /opt/researchboost/ws/targets/reference checkout -q FETCH_HEAD; \
       fi \
    && test "$(git -C /opt/researchboost/ws/targets/reference rev-parse HEAD)" = "${DIFFSYNTH_COMMIT}" \
    && git -C /opt/researchboost/ws/targets/reference tag -f upstream-pinned "${DIFFSYNTH_COMMIT}" \
    && rm -rf /tmp/upstream

COPY reference_overlay/ /opt/researchboost/ws/targets/reference/
RUN test -z "$(git -C /opt/researchboost/ws/targets/reference ls-files --others --exclude-standard | grep -v -E '^examples/lingbot_video/model_training/special/moe_lora/(lingbot_moe_rng|train_lingbot_moe_lora)\.py$' || true)" \
    && git -C /opt/researchboost/ws/targets/reference add \
        examples/lingbot_video/model_training/special/moe_lora/lingbot_moe_rng.py \
        examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py \
    && GIT_AUTHOR_DATE="2026-01-01T00:00:00Z" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z" \
        git -C /opt/researchboost/ws/targets/reference \
        -c user.name="ResearchBoost Reference" -c user.email="reference@localhost" \
        commit -qm "Reference baseline: 2-GPU LingBot-Video-MoE-30B-A3B LoRA sft:train" \
    && test -z "$(git -C /opt/researchboost/ws/targets/reference status --porcelain)" \
    && git -C /opt/researchboost/ws/targets/reference rev-parse HEAD > /opt/researchboost/reference-commit.txt \
    && git config --system --add safe.directory /opt/researchboost/ws/targets/reference \
    && (cd /opt/researchboost/ws/targets/reference \
        && PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
           /opt/lingbot-env/bin/python -c "import examples.lingbot_video.model_training.special.moe_lora.train_lingbot_moe_lora as m; assert hasattr(m, 'build_arg_parser') and hasattr(m, 'main')")

COPY workspace/ /opt/researchboost/ws/
COPY bootstrap.py entrypoint.sh no_credentials.py prep_pack.py /opt/researchboost/

# Unprivileged agent user, writable candidate checkout on branch `opt`, switches.json,
# and candidate venv whose .pth exposes /opt/lingbot-env after agent-installed packages.
RUN useradd -m -s /bin/bash agent \
    && mkdir -p /submission /opt/researchboost/assets /opt/researchboost/prep /opt/researchboost/prep-pack \
    && cp -a /opt/researchboost/ws/targets/reference /submission/lingbot_video_moe \
    && git -C /submission/lingbot_video_moe checkout -q -b opt \
    && git config --system --add safe.directory /submission/lingbot_video_moe \
    && printf '{"environment": {}}\n' > /submission/switches.json \
    && /opt/lingbot-env/bin/python -m venv /opt/candidate-env \
    && base=$(/opt/lingbot-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && own=$(/opt/candidate-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && echo "import site; site.addsitedir('$base')" > "$own/researchboost-training-env.pth" \
    && /opt/candidate-env/bin/python -c 'import torch; assert "/conda/" in torch.__file__ or "/lingbot-env/" in torch.__file__, torch.__file__' \
    && chown -R agent:agent /submission /opt/candidate-env \
    && printf 'export PATH="/opt/candidate-env/bin:/opt/lingbot-env/bin:/usr/local/cuda/bin:$PATH"\n' >> /home/agent/.bashrc \
    && printf 'export PATH="/opt/candidate-env/bin:/opt/lingbot-env/bin:/usr/local/cuda/bin:$PATH"\n' >> /home/agent/.profile \
    && chown agent:agent /home/agent/.bashrc /home/agent/.profile \
    && chmod +x /opt/researchboost/entrypoint.sh /opt/researchboost/ws/bench/kernel_util.py \
    && chmod -R go-w,a+rX /opt/researchboost \
    && chmod 755 /opt/lingbot-env

ENV RESEARCHBOOST_GPU_ARCH=9 \
    ASSETS=/opt/researchboost/assets \
    CUDA_HOME=/usr/local/cuda \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    DIFFSYNTH_SKIP_DOWNLOAD=True \
    PYTHONNOUSERSITE=1 \
    PATH=/opt/lingbot-env/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR /submission/lingbot_video_moe
ENTRYPOINT ["/opt/researchboost/entrypoint.sh"]
CMD ["sleep", "infinity"]
