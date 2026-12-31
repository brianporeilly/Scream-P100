# Scream P100 in a container: every engine for two Tesla P100 16 GB (sm_60) in one image. How to run it: docs/CONTAINER.md
#
#   podman build -t scream-p100 .
#   podman build -t scream-p100 --build-arg JOBS=4 --memory 12g --jobs 1 .    # a smaller build machine
#
# The build needs no GPU. Each engine has its own stage, so a change to one compiles only that one again. The runtime image has
# no compiler: Strata's server (taught Qwen4), its Python environment and the picture encoder, which setup.sh would otherwise
# make in the data folder, are built here at the same pinned versions. Models are never in the image.

# CUDA 12.4 or newer 12.x (CUDA 13 dropped sm_60). Ubuntu 24.04 brings g++-13, the newest that 12.4-12.7 accept
ARG CUDA_VERSION=12.6.3

# ---------------------------------------------------------------- toolchain
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS toolchain
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates cmake curl git python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*
# parallel compile jobs of one stage; an nvcc job takes 1-3 GB of RAM
ARG JOBS=8
ENV JOBS=${JOBS} HOSTCXX=g++-13 HOST_CXX=g++-13 CXX=g++-13 CC=gcc-13
WORKDIR /opt/scream-p100

# llama.cpp at the commit build.sh and setup.sh pin (LLAMA_COMMIT there; build.sh refuses another one)
FROM toolchain AS llama-pinned
ARG LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d
RUN git init -q third_party/llama.cpp && cd third_party/llama.cpp \
 && git remote add origin https://github.com/ggml-org/llama.cpp.git \
 && git fetch -q --depth 1 origin "$LLAMA_COMMIT" \
 && git -c advice.detachedHead=false checkout -q FETCH_HEAD

# ---------------------------------------------------------------- strata-split-2: Flash-Next, its low-RAM modes, Qwen4 on it
FROM llama-pinned AS split-src
COPY build.sh CMakeLists.txt ./
COPY scripts scripts
COPY engine engine
COPY engine-32g engine-32g

FROM split-src AS split-fnx
RUN bash build.sh

FROM split-src AS split-32g
RUN bash build.sh --32g

FROM split-src AS split-q35
RUN MODEL=q35 bash build.sh

# ---------------------------------------------------------------- q4e: Qwen4-35B-A3B
# engine-mg/tools, here and for m5n: sassfix.py, without which their build.sh quietly makes slower kernels
FROM toolchain AS q4e
COPY scripts scripts
COPY engine-mg/tools engine-mg/tools
COPY engine-q4e engine-q4e
RUN bash engine-q4e/build.sh

# ---------------------------------------------------------------- mg: Muse Glimmer 1.5, and m5n: Mistral 5 Nano
# Their build.sh refuses to start under 30 GiB of free RAM, to protect an engine running on the same machine. An image is built
# where none runs, so the limits are lower here
FROM toolchain AS mg
ENV BUILD_MIN_GIB=6 BUILD_STOP_GIB=2
# mg lends VRAM with strata-split-2's code (its build.sh compiles this one file of engine/)
COPY engine/src/elastic.cpp engine/src/elastic.hpp engine/src/
COPY engine-mg engine-mg
RUN bash engine-mg/build.sh || { tail -n 60 engine-mg/mg.log; exit 1; }

FROM toolchain AS m5n
ENV BUILD_MIN_GIB=6 BUILD_STOP_GIB=2
COPY engine-mg/tools engine-mg/tools
COPY engine-m5n engine-m5n
RUN bash engine-m5n/build.sh || { tail -n 60 engine-m5n/m5n.log; exit 1; }

# The tokenizer and picture encoder of both, on a llama.cpp that knows muse-glimmer and nemochonk (b8cf501a3 or newer).
# GGML_NATIVE=OFF: AVX2 code, not code for the CPU that happens to build the image
FROM toolchain AS llama-serve
ARG LLAMA_SERVE_COMMIT=5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
RUN git init -q /opt/llama.cpp && cd /opt/llama.cpp \
 && git remote add origin https://github.com/ggml-org/llama.cpp.git \
 && git fetch -q --depth 1 origin "$LLAMA_SERVE_COMMIT" \
 && git -c advice.detachedHead=false checkout -q FETCH_HEAD \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF \
 && cmake --build build --target mtmd -j "$JOBS"
COPY engine-m5n/serve engine-m5n/serve
RUN L=/opt/llama.cpp; I="-I$L/include -I$L/ggml/include -I$L/tools/mtmd"; cd engine-m5n/serve \
 && $CXX -O2 -std=c++17 $I -o m5n_tok m5n_tok.cpp -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin \
 && $CXX -O2 -std=c++17 $I -o m5n_vis m5n_vis.cpp -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin

# ---------------------------------------------------------------- ink2: Inkling 2 Mini
# build.sh configures its llama.cpp for the CPU it runs on. Configured here first, with the commit build.sh names, the folder
# keeps GGML_NATIVE=OFF (AVX2, as above) when build.sh goes on with it. OMP_NUM_THREADS is what nproc, build.sh's -j, answers
FROM toolchain AS ink2
COPY engine-inkling2 engine-inkling2
RUN set -e; LC=$(sed -n 's/^LC=\([0-9a-f]*\);.*/\1/p' engine-inkling2/build.sh); [ -n "$LC" ]; \
    L=engine-inkling2/build/llama.cpp; mkdir -p $L; \
    curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/$LC.tar.gz" | tar xz -C $L --strip-components=1; \
    cmake -S $L -B $L/build -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null; \
    OMP_NUM_THREADS=$JOBS bash engine-inkling2/build.sh || { tail -n 60 engine-inkling2/build/llama.cpp.*.log; exit 1; }; \
    grep -q '^GGML_NATIVE:BOOL=OFF' $L/build/CMakeCache.txt; grep -q '^GGML_AVX2:BOOL=ON' $L/build/CMakeCache.txt

# ---------------------------------------------------------------- Strata v0.2.9's server, as setup.sh makes it
FROM llama-pinned AS strata
ARG STRATA_TAG=v0.2.9
ARG STRATA_COMMIT=c62d5e3a15b40ea51c96aae9e8d36928965f53ab
RUN git -c advice.detachedHead=false clone -q --depth 1 --branch "$STRATA_TAG" https://github.com/Niko1221/Strata.git /opt/strata \
 && [ "$(git -C /opt/strata rev-parse HEAD)" = "$STRATA_COMMIT" ] \
 && python3 -m venv /opt/strata/.venv \
 && /opt/strata/.venv/bin/pip install -q --no-cache-dir -r /opt/strata/requirements.txt \
 && touch /opt/strata/.venv/.setup-ok
COPY engine-q35/serve_qwen4.py engine-q35/serve_qwen4.py
COPY engine-q35/serve_extra engine-q35/serve_extra
# the encoder after serve_qwen4.py, which changes one of its headers; no NCCL: the runtime image has none, and one card runs it
RUN python3 engine-q35/serve_qwen4.py /opt/strata \
 && cmake -S /opt/strata/tools/vision -B /tmp/vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=$PWD/third_party/llama.cpp \
      -DSTRATA_VISION_CUDA=ON -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_HOST_COMPILER=$HOSTCXX \
 && cmake --build /tmp/vision --target strata-vision -j "$JOBS" \
 && install -D /tmp/vision/bin/strata-vision /opt/strata/build-vision/bin/strata-vision \
 && rm -rf /tmp/vision
# Hugging Face's downloader, for the models without a setup script (Muse Glimmer 1.5, Mistral 5 Nano)
RUN python3 -m venv /opt/hf && /opt/hf/bin/pip install -q --no-cache-dir huggingface_hub==2.8.0

# ---------------------------------------------------------------- the image
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git libgomp1 numactl python3 tini \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory /opt/strata
COPY --from=toolchain /usr/local/cuda/lib64/libcublas.so.12 /usr/local/cuda/lib64/libcublasLt.so.12 /usr/local/lib/
RUN ldconfig
COPY --from=strata /opt/hf /opt/hf
COPY --from=strata /opt/strata /opt/strata
COPY --from=llama-serve /opt/llama.cpp/build/bin /opt/llama.cpp/build/bin
COPY --from=llama-serve /opt/llama.cpp/gguf-py /opt/llama.cpp/gguf-py

WORKDIR /opt/scream-p100
COPY . .
COPY --from=llama-pinned /opt/scream-p100/third_party/llama.cpp/gguf-py third_party/llama.cpp/gguf-py
COPY --from=split-fnx /opt/scream-p100/build/split/strata-split-2 build/split/
COPY --from=split-32g /opt/scream-p100/build-32g/split/strata-split-2 build-32g/split/
COPY --from=split-q35 /opt/scream-p100/build-q35/split/strata-split-2 build-q35/split/
COPY --from=q4e /opt/scream-p100/engine-q4e/build/q4e engine-q4e/build/
COPY --from=mg /opt/scream-p100/engine-mg/mg engine-mg/
COPY --from=m5n /opt/scream-p100/engine-m5n/m5n engine-m5n/
COPY --from=llama-serve /opt/scream-p100/engine-m5n/serve/m5n_tok /opt/scream-p100/engine-m5n/serve/m5n_vis engine-m5n/serve/
COPY --from=ink2 /opt/scream-p100/engine-inkling2/build/ink2_* engine-inkling2/build/
COPY --from=ink2 /opt/scream-p100/engine-inkling2/build/llama.cpp/build/bin engine-inkling2/build/llama.cpp/build/bin
COPY --from=ink2 /opt/scream-p100/engine-inkling2/build/llama.cpp/gguf-py engine-inkling2/build/llama.cpp/gguf-py
COPY --chmod=0755 container/entrypoint.sh /usr/local/bin/scream

ENV PATH=/opt/hf/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
VOLUME /data
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "scream"]
CMD ["help"]
