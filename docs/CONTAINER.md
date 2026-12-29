# Scream P100 in a container (podman, Docker)

One image with every engine for **two Tesla P100 16 GB** (sm_60): `q4e`, `strata-split-2` (Flash-Next, its low-RAM modes, and
Qwen4-35B-A3B), `ink2`, `mg` and `m5n`. The models are not in it: they go into a folder on the host, mounted at `/data`.
Builds for other cards (P40, M40, P5000, K6000) and the four-card build are not in the image.

## The GPU host

- Two P100 and an NVIDIA driver that still supports Pascal (the 580 branch is the last one).
- The [other requirements](../README.md#-requirements) are the same as without a container: Above 4G Decoding, `iommu=pt` with VT-d, the RAM and disk
  each model needs.
- A CPU with **AVX2**. The image's tokenizers and picture encoders are built for it, not for the CPU that built the image.
- The NVIDIA Container Toolkit, and for podman a CDI file. Write it again after every driver update or change of cards:

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk cdi list      # nvidia.com/gpu=0, nvidia.com/gpu=1, ...
```

## Build

```bash
podman build -t scream-p100 .
```

The build needs no GPU, so it can run on another machine than the one with the P100s. On a small one, or one that is in use, give it fewer jobs and a
limit:

```bash
podman build -t scream-p100 --build-arg JOBS=3 --jobs 3 --memory 5g --memory-swap 5g .
```

`JOBS` is the compile jobs inside a stage, `--jobs` the stages at a time, `--memory` the limit of each stage. **Do not build on the GPU host
while an engine runs there:** the engine holds most of the RAM.

To copy the image to the GPU host without a registry:

```bash
podman save scream-p100 | ssh gpuhost podman load
```

## Run

The commands below share these options. Put them in a shell variable, or write them out:

```bash
OPTS="--rm --device nvidia.com/gpu=0 --device nvidia.com/gpu=1 --security-opt label=disable --shm-size 1g -v /srv/models:/data"
```

- `--device nvidia.com/gpu=N`: the two P100, by their numbers in `nvidia-ctk cdi list`. With exactly two cards in the host, `nvidia.com/gpu=all` does it.
- `--security-opt label=disable`: on hosts with SELinux (Fedora, RHEL), so the container may use the cards and the mounted folder.
- `/srv/models`: any folder on the host with room for the models.

Check the cards first. Both have to be listed:

```bash
podman run $OPTS scream-p100 nvidia-smi
```

### Qwen4-35B-A3B on q4e

```bash
podman run -it $OPTS scream-p100 setup /data/qwen4-35b --model qwen4_35b      # once: 36 GB, resumes when run again
podman run -d --name scream $OPTS -p 127.0.0.1:8080:8080 scream-p100 run /data/qwen4-35b
```

That is four chats at once. For one chat at a time, which reads faster, add `--config /data/qwen4-35b/profile-one.json`.

### Flash-Next 125B and Edge0-145B on strata-split-2

```bash
podman run -it $OPTS scream-p100 setup /data/flash-next                       # IQ3_S, 96 GB of RAM; --ram 64 for 64 GB
podman run -d --name scream $OPTS -p 127.0.0.1:8080:8080 scream-p100 run /data/flash-next
```

`setup` takes every option of [`setup.sh`](../setup.sh) (`--model q4_k_xl`, `--model edge0`, `--ram 32 --coder`, ...), except the ones for other cards (`--p5000`).

### Inkling 2 Mini on ink2

```bash
podman run -it $OPTS scream-p100 ink2-setup /data/inkling2                    # once: 20 GB
podman run -d --name scream $OPTS -p 127.0.0.1:8080:8080 scream-p100 ink2-run /data/inkling2 256k
```

Its `INK2_*` switches go in with `-e`. On one P100: one `--device` and `-e INK2_CARDS=1`.

### Muse Glimmer 1.5 on mg

```bash
podman run -it $OPTS scream-p100 hf download meta-models/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --local-dir /data/glimmer
podman run -d --name scream $OPTS -p 127.0.0.1:8080:8080 scream-p100 mg --model /data/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --drafter /data/glimmer/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -c 262144
```

### Mistral 5 Nano on m5n

```bash
podman run -it $OPTS scream-p100 hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir /data/nano
podman run -d --name scream $OPTS -p 127.0.0.1:8080:8080 scream-p100 m5n --model /data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mmproj /data/nano/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 128k
```

If a download needs a Hugging Face token, set `HF_TOKEN` in your shell and add `-e HF_TOKEN` to that command.

### Is it up?

```bash
podman logs -f scream
curl http://127.0.0.1:8080/health      # "loaded": true once the model is in; Flash-Next takes about 5 minutes
podman stop -t 60 scream
```

Only one engine at a time fits on the cards.

## Good to know

- **Who can reach the API.** Inside the container the servers listen on every address, so `-p` decides. `-p 127.0.0.1:8080:8080` is this machine
  only; `-p 8080:8080` opens it to the network. Strata's server (`run`) can ask for a key: `-e STRATA_API_KEY=...`. The other three servers have none:
  put a proxy that does in front of them.
- **Another container calls it by name.** Strata's server refuses host names it does not know. Name yours: `-e STRATA_ALLOWED_HOSTS=scream`.
- **Two-socket boards.** `run` spreads the host memory over both NUMA nodes with `numactl`. Podman 6.2 lets it; where the container's log says
  `set_mempolicy: Operation not permitted`, add `--cap-add SYS_NICE`.
- **`Q4E_READ_POWER`, `M5N_READ_POWER`, `MG_READ_POWER` do not work here.** They change the cards' power limit through `sudo nvidia-smi`, which a
  container cannot. Set a limit on the host instead: `sudo nvidia-smi -pl 185`.
- **Profiles hold the container's paths** (`/opt/scream-p100/...`, `/data/...`). A data folder set up outside the container has a `profile.json` with
  the host's: its models can be used again, with a new folder for the rest: `setup /data/new --models /data/old/models --model ...`.
- **After an update of the image** an existing `profile.json` is kept, as `setup.sh` always does. Delete it and run `setup` again to have the current one.

## Docker

The image and the commands are the same; only the card and SELinux options differ:

```bash
docker build -f Containerfile -t scream-p100 .
OPTS="--rm --gpus all --shm-size 1g --cap-add SYS_NICE -v /srv/models:/data"
```

With more than two cards in the host: `--gpus '"device=0,1"'`.
