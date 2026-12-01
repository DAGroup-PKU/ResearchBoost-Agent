# Base MUSA runtime image for 8x MTT S5000 (MP31, 80 GiB) running MiniMax-H3 DiffusionNFT.
# Pinned to the verified digest tested on MTT S5000 (both Driver 3.3.5 and Driver 5.2.0).
ARG BASE_IMAGE=registry.mthreads.com/mcconline/inference/sglang:v0.5.10.post1-ph1-4.3.5-torch2.9.0-20260618@sha256:ed0989ac95fe71f772cc736628b8de84b09fd4beb36376830c3c9c117ad041bb
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1

# GitHub mirror for hosts where github.com is slow or unreachable; every clone below is pinned by full commit SHA.
ARG GITHUB_MIRROR=https://github.com
ARG VERL_COMMIT=2b4ed6826a39205838d0ca004bdd942334dbe4b6
ARG VERL_OMNI_COMMIT=dc8c7fafddf407cf5768965eaffb4f8c8dd1b03c
ARG VLLM_OMNI_COMMIT=6039984e397d3b4b28afd4538fa0207594e3ecba

# Root-owned training environment exposed at /opt/minimax-h3-env for the judge and reference runs.
# Prefer the base image's sglang-default virtualenv when present, making /root traversable (not listable)
# for the unprivileged agent user.
RUN mkdir -p /opt/researchboost/ws/targets /opt/researchboost/assets \
    && if [ ! -x /opt/minimax-h3-env/bin/python ]; then \
         if [ -x /root/.virtualenvs/sglang-default/bin/python ]; then \
           chmod 711 /root \
           && chmod -R a+rX /root/.virtualenvs/sglang-default \
           && ln -sfn /root/.virtualenvs/sglang-default /opt/minimax-h3-env; \
         else \
           BASE_PY="$(command -v python3)"; \
           mkdir -p /opt/minimax-h3-env/bin; \
           ln -sf "$BASE_PY" /opt/minimax-h3-env/bin/python; \
           ln -sf "$BASE_PY" /opt/minimax-h3-env/bin/python3; \
         fi; \
       fi \
    && /opt/minimax-h3-env/bin/python -m pip freeze > /opt/researchboost/installed-packages.txt

# Clone the three public upstream repositories at their exact pinned commits, apply the minimal
# MUSA S5000 bring-up patches (platform plugin, CPU-offload colocate sleep/wake, native ops), and
# snapshot the combined reference tree under /opt/researchboost/ws/targets/reference (tagged baseline-ref).
COPY patches/ /tmp/musa_patches/
RUN set -eu; \
    REF=/opt/researchboost/ws/targets/reference; \
    mkdir -p "$REF"; \
    for spec in \
      "verl|${GITHUB_MIRROR}/verl-project/verl.git|${VERL_COMMIT}|verl_musa_s5000.patch" \
      "verl-omni|${GITHUB_MIRROR}/verl-project/verl-omni.git|${VERL_OMNI_COMMIT}|verl_omni_musa_s5000.patch" \
      "vllm-omni|${GITHUB_MIRROR}/vllm-project/vllm-omni.git|${VLLM_OMNI_COMMIT}|vllm_omni_musa_s5000.patch"; do \
      OLDIFS="$IFS"; IFS='|'; set -- $spec; IFS="$OLDIFS"; \
      name="$1"; url="$2"; commit="$3"; patch="$4"; \
      mkdir -p "$REF/$name"; \
      git -C "$REF/$name" init -q; \
      git -C "$REF/$name" remote add origin "$url"; \
      git -C "$REF/$name" fetch -q --depth 1 origin "$commit"; \
      git -C "$REF/$name" checkout -q FETCH_HEAD; \
      test "$(git -C "$REF/$name" rev-parse HEAD)" = "$commit"; \
      git -C "$REF/$name" apply "/tmp/musa_patches/$patch"; \
      rm -rf "$REF/$name/.git"; \
    done; \
    rm -rf /tmp/musa_patches; \
    git -C "$REF" init -q; \
    git -C "$REF" add -A; \
    GIT_AUTHOR_NAME=reference GIT_AUTHOR_EMAIL=reference@localhost GIT_AUTHOR_DATE="2026-11-26T16:22:41+0800" \
    GIT_COMMITTER_NAME=reference GIT_COMMITTER_EMAIL=reference@localhost GIT_COMMITTER_DATE="2026-11-26T16:22:41+0800" \
      git -C "$REF" commit -qm "Baseline S5000 MiniMax-H3 LoRA DiffusionNFT reference"; \
    git -C "$REF" tag baseline-ref

COPY workspace/ /opt/researchboost/ws/
COPY bootstrap.py entrypoint.sh no_credentials.py /opt/researchboost/

# Create unprivileged agent user, candidate checkout under /submission/minimax_h3_diffusion_nft,
# and agent-owned overlay environment /opt/candidate-env inheriting the base training packages.
RUN id -u agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent \
    && mkdir -p /submission/minimax_h3_diffusion_nft /opt/researchboost/assets \
    && cp -a /opt/researchboost/ws/targets/reference/. /submission/minimax_h3_diffusion_nft/ \
    && git -C /submission/minimax_h3_diffusion_nft checkout -q -b opt \
    && printf '{"environment": {}}\n' > /submission/switches.json \
    && /opt/minimax-h3-env/bin/python -m venv /opt/candidate-env \
    && base="$(/opt/minimax-h3-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && own="$(/opt/candidate-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && echo "import site; site.addsitedir('$base')" > "$own/researchboost-training-env.pth" \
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
