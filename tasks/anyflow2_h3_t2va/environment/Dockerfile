# Base image: PyTorch 2.8.0 + CUDA 12.8 + cuDNN 9 (devel: includes nvcc & headers for custom CUDA/Triton extensions).
# Override BASE_IMAGE via --extra-docker-compose if pulling through a mirror or preloaded local tag.
ARG BASE_IMAGE=docker.m.daocloud.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
FROM ${BASE_IMAGE} AS env-base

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

# Frozen training & judge environment (/opt/anyflow2-env): symlink to /opt/conda, root-owned and read-only to agent.
COPY constraints.txt /opt/researchboost/constraints.txt
RUN ln -sfn /opt/conda /opt/anyflow2-env \
    && orig_torch="$(/opt/anyflow2-env/bin/python -c 'import torch; print(torch.__version__)')" \
    && /opt/anyflow2-env/bin/pip install --no-cache-dir --prefer-binary --upgrade-strategy only-if-needed \
        ${PIP_INDEX_URL:+-i "$PIP_INDEX_URL"} \
        -r /opt/researchboost/constraints.txt \
    && /opt/anyflow2-env/bin/python -c "import torch, diffusers, transformers, peft, accelerate, safetensors, einops, omegaconf, scipy, huggingface_hub; \
        assert torch.__version__ == '${orig_torch}', f'torch version drifted: {torch.__version__} != ${orig_torch}'; \
        from diffusers import MiniMaxH3Transformer3DModel, AutoencoderKLMiniMaxH3; \
        from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds; \
        print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'diffusers:', diffusers.__version__, 'transformers:', transformers.__version__, 'peft:', peft.__version__, 'hf_hub:', huggingface_hub.__version__)" \
    && /opt/anyflow2-env/bin/pip freeze > /opt/researchboost/installed-packages.txt

FROM env-base AS final

ARG GITHUB_MIRROR=https://github.com
# Clone exact upstream NVlabs/AnyFlow at pinned commit 4574824f514fbd34db6e67e4e80ba52dd31e254c
# (uses bundled git tarball when present for reliable offline builds, else fetches from GITHUB_MIRROR),
# then apply one clean, documented reference baseline commit (2-GPU MiniMax-H3 AnyFlow 2.0 shared-base dual-LoRA r=256).
ARG ANYFLOW_COMMIT=4574824f514fbd34db6e67e4e80ba52dd31e254c
COPY upstream/ /tmp/upstream/
RUN mkdir -p /opt/researchboost/ws/targets \
    && if [ -f "/tmp/upstream/anyflow-${ANYFLOW_COMMIT}.tar.gz" ]; then \
         mkdir -p /opt/researchboost/ws/targets/reference \
         && tar --no-same-owner --warning=no-unknown-keyword -xzf "/tmp/upstream/anyflow-${ANYFLOW_COMMIT}.tar.gz" -C /opt/researchboost/ws/targets/reference \
         && chown -R root:root /opt/researchboost/ws/targets/reference \
         && git -C /opt/researchboost/ws/targets/reference config remote.origin.url "file:///dev/null"; \
       else \
         git init -q /opt/researchboost/ws/targets/reference \
         && git -C /opt/researchboost/ws/targets/reference sparse-checkout init --cone \
         && git -C /opt/researchboost/ws/targets/reference sparse-checkout set AnyFlow2.0/anyflow AnyFlow2.0/options \
         && git -C /opt/researchboost/ws/targets/reference remote add origin "${GITHUB_MIRROR}/NVlabs/AnyFlow.git" \
         && git -C /opt/researchboost/ws/targets/reference fetch -q --depth 1 --filter=blob:none origin "${ANYFLOW_COMMIT}" \
         && git -C /opt/researchboost/ws/targets/reference checkout -q FETCH_HEAD \
         && git -C /opt/researchboost/ws/targets/reference config remote.origin.url "file:///dev/null"; \
       fi \
    && test "$(git -C /opt/researchboost/ws/targets/reference rev-parse HEAD)" = "${ANYFLOW_COMMIT}" \
    && git -C /opt/researchboost/ws/targets/reference tag -f upstream-pinned "${ANYFLOW_COMMIT}" \
    && rm -rf /tmp/upstream

COPY reference_overlay/ /opt/researchboost/ws/targets/reference/
RUN test -z "$(git -C /opt/researchboost/ws/targets/reference ls-files --others --exclude-standard | grep -v -E '^AnyFlow2\.0/anyflow/trainers/(h3_anyflow2_rng|train_h3_t2va_shared)\.py$' || true)" \
    && git -C /opt/researchboost/ws/targets/reference add \
        AnyFlow2.0/anyflow/trainers/h3_anyflow2_rng.py \
        AnyFlow2.0/anyflow/trainers/train_h3_t2va_shared.py \
    && GIT_AUTHOR_DATE="2026-01-01T00:00:00Z" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z" \
        git -C /opt/researchboost/ws/targets/reference \
        -c user.name="ResearchBoost Reference" -c user.email="reference@localhost" \
        commit -qm "Reference baseline: 2-GPU MiniMax-H3 AnyFlow 2.0 data-free T2VA dual-LoRA r=256" \
    && test -z "$(git -C /opt/researchboost/ws/targets/reference status --porcelain)" \
    && git -C /opt/researchboost/ws/targets/reference rev-parse HEAD > /opt/researchboost/reference-commit.txt \
    && git config --system --add safe.directory /opt/researchboost/ws/targets/reference \
    && (cd /opt/researchboost/ws/targets/reference/AnyFlow2.0 \
        && PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
           /opt/anyflow2-env/bin/python -c "import anyflow.trainers.train_h3_t2va_shared as m; assert hasattr(m, 'build_arg_parser') and hasattr(m, 'main')")

COPY workspace/ /opt/researchboost/ws/
COPY bootstrap.py entrypoint.sh no_credentials.py prep_pack.py /opt/researchboost/

# Unprivileged agent user, writable candidate checkout on branch `opt`, switches.json,
# and candidate venv whose .pth exposes /opt/anyflow2-env after agent-installed packages.
RUN useradd -m -s /bin/bash agent \
    && mkdir -p /submission /opt/researchboost/assets /opt/researchboost/prep /opt/researchboost/prep-pack \
    && cp -a /opt/researchboost/ws/targets/reference /submission/anyflow2_h3_t2va \
    && git -C /submission/anyflow2_h3_t2va checkout -q -b opt \
    && git config --system --add safe.directory /submission/anyflow2_h3_t2va \
    && printf '{"environment": {}}\n' > /submission/switches.json \
    && /opt/anyflow2-env/bin/python -m venv /opt/candidate-env \
    && base=$(/opt/anyflow2-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && own=$(/opt/candidate-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && echo "import site; site.addsitedir('$base')" > "$own/researchboost-training-env.pth" \
    && /opt/candidate-env/bin/python -c 'import torch; assert "/conda/" in torch.__file__ or "/anyflow2-env/" in torch.__file__, torch.__file__' \
    && chown -R agent:agent /submission /opt/candidate-env \
    && printf 'export PATH="/opt/candidate-env/bin:/opt/anyflow2-env/bin:/usr/local/cuda/bin:$PATH"\n' >> /home/agent/.bashrc \
    && printf 'export PATH="/opt/candidate-env/bin:/opt/anyflow2-env/bin:/usr/local/cuda/bin:$PATH"\n' >> /home/agent/.profile \
    && chown agent:agent /home/agent/.bashrc /home/agent/.profile \
    && chmod +x /opt/researchboost/entrypoint.sh /opt/researchboost/ws/bench/kernel_util.py \
    && chmod -R go-w,a+rX /opt/researchboost \
    && chmod 755 /opt/anyflow2-env

ENV RESEARCHBOOST_GPU_ARCH=9 \
    ASSETS=/opt/researchboost/assets \
    CUDA_HOME=/usr/local/cuda \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PYTHONNOUSERSITE=1 \
    PATH=/opt/anyflow2-env/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR /submission/anyflow2_h3_t2va
ENTRYPOINT ["/opt/researchboost/entrypoint.sh"]
CMD ["sleep", "infinity"]
