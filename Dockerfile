# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ROCm-LS 26.08 targets ROCm 7.15 / 10.0 on Ubuntu 24.04 (Python 3.12). A public
# rocm/dev-ubuntu-24.04:7.15 image is not published yet, so this builds against the
# 7.2 image by default. The RUN block below selects requirements/rocm-<version>.txt
# from the image's own ROCm version, so pass --build-arg BASE_IMAGE=<7.15 image> to
# target the 26.08 stack once such an image is available.
ARG BASE_IMAGE=rocm/dev-ubuntu-24.04:7.2-complete
FROM ${BASE_IMAGE}

COPY . /rocm-ls-examples

WORKDIR /rocm-ls-examples

# Set ROCm environment variables
ENV HIP_PATH=/opt/rocm
ENV PATH=$HIP_PATH/bin:$PATH
ENV ROCM_PATH=/opt/rocm
ENV LD_LIBRARY_PATH=$HIP_PATH/lib:$LD_LIBRARY_PATH
ENV ROCM_HOME=/opt/rocm

# Install system dependencies for hipCIM and MONAI

RUN apt-get update && \
    apt-get install -y software-properties-common lsb-release gnupg && \
    apt-key adv --fetch-keys https://apt.kitware.com/keys/kitware-archive-latest.asc && \
    add-apt-repository -y "deb https://apt.kitware.com/ubuntu/ $(lsb_release -cs) main" && \
    apt-get update && \
    apt-get install -y git wget gcc g++ ninja-build git-lfs \
                       yasm libopenslide-dev python3 python3-venv \
                       python3-dev libpython3-dev \
                       cmake libvips supervisor \
                       libxcb1 libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 && \
    if ! dpkg -s amdgpu-install >/dev/null 2>&1; then \
        rm -f /etc/apt/sources.list.d/amdgpu.list /etc/apt/sources.list.d/rocm.list && \
        ROCM_VERSION=$(cat /opt/rocm/.info/version) && \
        UBUNTU_CODENAME=$(lsb_release -cs) && \
        echo "Detected ROCm version: ${ROCM_VERSION}, Ubuntu codename: ${UBUNTU_CODENAME}" && \
        MAJOR=$(echo ${ROCM_VERSION} | cut -d. -f1) && \
        MINOR=$(echo ${ROCM_VERSION} | cut -d. -f2) && \
        PATCH=$(echo ${ROCM_VERSION} | cut -d. -f3) && \
        PATCH=${PATCH:-0} && \
        VERNUM=$((MAJOR * 10000 + MINOR * 100 + PATCH)) && \
        if [ "${PATCH}" = "0" ]; then SHORT_VERSION="${MAJOR}.${MINOR}"; else SHORT_VERSION="${MAJOR}.${MINOR}.${PATCH}"; fi && \
        AMDGPU_URL="https://repo.radeon.com/amdgpu-install/${SHORT_VERSION}/ubuntu/${UBUNTU_CODENAME}/amdgpu-install_${SHORT_VERSION}.${VERNUM}-1_all.deb" && \
        echo "Downloading: ${AMDGPU_URL}" && \
        wget "${AMDGPU_URL}" -O amdgpu-install.deb && \
        apt-get update && \
        DEBIAN_FRONTEND=noninteractive apt-get install -y ./amdgpu-install.deb && \
        rm -f amdgpu-install.deb; \
    else \
        echo "amdgpu-install already present, skipping install"; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends amdgpu-lib && \
    apt-get install -y --no-install-recommends rocjpeg rocjpeg-dev rocthrust-dev \
                    hipcub hipblas hipblas-dev hipfft hipsparse \
                    hiprand rocsolver rocrand-dev rocm-hip-sdk && \
    rm -rf /var/lib/apt/lists/*


# Set up Python venv
WORKDIR /rocm-ls-examples
RUN python3 -m venv /venv

# Upgrade pip, setuptools, and wheel first
RUN /venv/bin/python -m pip install --upgrade pip setuptools wheel

# Install requirements using the versioned requirements/ structure.
# 1. Base layer (pure Python, GPU-vendor-neutral)
# 2. ROCm-specific layer (torch ROCm wheel + AMD PyPI packages)
RUN ROCM_FULL=$(cat /opt/rocm/.info/version | cut -d. -f1,2,3) && \
    ROCM_SHORT=$(echo ${ROCM_FULL} | cut -d. -f1,2) && \
    echo "Detected ROCm ${ROCM_FULL} (short: ${ROCM_SHORT})" && \
    /venv/bin/pip install -r requirements/base.txt && \
    ROCM_REQ="requirements/rocm-${ROCM_FULL}.txt" && \
    if [ ! -f "${ROCM_REQ}" ]; then \
        echo "No exact match for ${ROCM_REQ}, falling back to rocm-7.2.txt" && \
        ROCM_REQ="requirements/rocm-7.2.txt"; \
    fi && \
    echo "Installing ROCm requirements from ${ROCM_REQ}" && \
    /venv/bin/pip install \
        --extra-index-url https://pypi.amd.com/rocm-${ROCM_FULL}/simple/ \
        -r ${ROCM_REQ}

# The AMD ROCm pip SDK (amd-cupy/amd-hipcim deps) ships its shared libraries under
# site-packages/_rocm_sdk_*/lib, which are NOT on the dynamic loader path — so
# `import cupy` fails with libamdhip64.so.7 / libhipblas.so.3 until we register them.
RUN SP="$(/venv/bin/python -c 'import site; print(site.getsitepackages()[0])')" && \
    ls -d "${SP}"/_rocm_sdk_*/lib > /etc/ld.so.conf.d/rocm-sdk.conf 2>/dev/null && \
    ldconfig || echo "no _rocm_sdk_* libs to register (skipping ldconfig)"

# Copy supervisord config
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Set venv in PATH for runtime (after all build steps are complete)
ENV PATH="/venv/bin:$PATH"

# Expose the Dash app port
EXPOSE 8501

# Entrypoint: set CPATH dynamically at runtime
# Using shell form to allow variable expansion
CMD CLANG_VER=$(ls /opt/rocm/lib/llvm/lib/clang 2>/dev/null | sort -V | tail -1) && \
    echo "=========================================" && \
    if [ -n "$CLANG_VER" ]; then \
        export CPATH="/opt/rocm/lib/llvm/lib/clang/${CLANG_VER}/include" && \
        echo "  CLANG_VER: ${CLANG_VER}" && \
        echo "  CPATH: ${CPATH}"; \
    else \
        echo "  WARNING: Could not detect Clang version in /opt/rocm/lib/llvm/lib/clang" && \
        echo "  CPATH not set"; \
    fi && \
    echo "=========================================" && \
    exec /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
