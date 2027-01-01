# Two-box TabbyAPI image (`tabbyapi-exl3-twobox:latest`)

OpenAI-compatible **TabbyAPI** server for the **front** node (embedding + layers `[0, K)`)
of a two-PC split deployment, paired with **`serve_back.py`** on the **back** node
(layers `[K, N)` + final norm + head). The two nodes talk over the `Exl3Link` TCP transport
(`CMD_HOP` / `CMD_RESET` / `CMD_TOKEN` / `CMD_LOGITS`), see `tests/docs/TWO-BOX-ARCHITECTURE.md`.

Built on top of `tabbyapi-exl3:offline` (torch 2.10+cu128, the `exllamav3_ext` toolchain and
TabbyAPI already present). The image replaces the base's `exllamav3` 1.7.4 wheel with the
`exllamav3-twobox` fork and the TabbyAPI backend with the two-box-patched version.

## Files

| File | Purpose |
|---|---|
| `Dockerfile.twobox` | the image build (`FROM tabbyapi-exl3:offline`) |
| `.dockerignore` | build-context exclusions |
| `apply_tabbyapi_two_box.py` | idempotent patch for TabbyAPI's `backends/exllamav3/model.py` |
| `tabbyapi-model.py.patch` | the resulting unified diff (documentation) |

## Front-node environment variables

Read by the patched TabbyAPI backend (`ExllamaV3Container.create`). When `EXL3_TB_ROLE` is
set, the node keeps only the embedding and layers `[0, K)` and links to the back box; the
link connects after the model load, before warmup.

| Variable | Meaning | Default |
|---|---|---|
| `EXL3_TB_ROLE` | `front` (this node) — enables the split | unset (single node) |
| `EXL3_TB_SPLIT_LAYER` | `K`, the layer index the model divides at | — |
| `EXL3_TB_HOST` | back node host | `127.0.0.1` |
| `EXL3_TB_PORT` | back node port | `25000` |
| `EXL3_TB_KEY_FILE` | shared HMAC-SHA256 key file (>= 32 bytes) | none |

The back node is **not** run through TabbyAPI — it runs `serve_back.py` (shipped in the image
at `/opt/exllamav3-twobox/serve_back.py`).

## Build (on the build server, e.g. num7)

The build context needs the fork (with its prebuilt `exllamav3_ext*.so`) and the patched
TabbyAPI sources side by side. Stage them, then build:

```bash
# 1. patch the TabbyAPI backend (idempotent)
python /srv/llm/exl3-build/twobox/docker/apply_tabbyapi_two_box.py \
    /srv/llm/tabbyapi-server/tabbyAPI-src/backends/exllamav3/model.py

# 2. stage the build context
rm -rf /srv/llm/twobox-image && mkdir -p /srv/llm/twobox-image
rsync -a --exclude .git --exclude build --exclude __pycache__ \
    /srv/llm/exl3-build/twobox/            /srv/llm/twobox-image/twobox/
rsync -a --exclude __pycache__ \
    /srv/llm/tabbyapi-server/tabbyAPI-src/ /srv/llm/twobox-image/tabbyAPI-src/
cp /srv/llm/exl3-build/twobox/docker/Dockerfile.twobox /srv/llm/twobox-image/Dockerfile
cp /srv/llm/exl3-build/twobox/docker/.dockerignore     /srv/llm/twobox-image/.dockerignore

# 3. build (EXLLAMA_NOCOMPILE=1 skips nvcc; the prebuilt .so is copied in)
cd /srv/llm/twobox-image
docker build -t tabbyapi-exl3-twobox:latest .
```

## Transfer to the front node (e.g. num1)

```bash
docker save tabbyapi-exl3-twobox:latest | \
    ssh user1@192.168.10.103 'docker load'
```

## Run

### Back node (num7) — `serve_back.py`

```bash
docker run -d --name two-back --gpus all --ipc=host \
  -e PYTHONUNBUFFERED=1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -p 25000:25000 \
  -v /srv/llm/models/Qwen4-35B-N20B-A3B-Uncensored-EXL3-SC-4.22bpw-H8-V8-NG8:/models/qwen4-exl3:ro \
  -v /srv/llm/exl3.key:/keys/exl3.key:ro \
  -v exl3-triton-cache:/root/.triton \
  tabbyapi-exl3-twobox:latest \
  /opt/exl3/bin/python /opt/exllamav3-twobox/serve_back.py \
    --model-dir /models/qwen4-exl3 --split-layer 13 \
    --host 0.0.0.0 --port 25000 --key-file /keys/exl3.key --max-seq-len 16384
```

Wait for `-- two-box back: waiting for the front...` in `docker logs two-back`.

### Front node (num1) — TabbyAPI

`config.yml` must point `model_dir` at the mounted models root and `model_name` at the model
directory. For a front node restricted to the idle GPUs, set `gpu_split` to one budget per
visible GPU (or `gpu_split_auto: true`). Example with the split on GPUs 4-7:

```bash
docker run -d --name tabbyapi-twobox --gpus all --ipc=host \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=4,5,6,7 \
  -e EXL3_TB_ROLE=front -e EXL3_TB_SPLIT_LAYER=13 \
  -e EXL3_TB_HOST=192.168.10.229 -e EXL3_TB_PORT=25000 \
  -e EXL3_TB_KEY_FILE=/keys/exl3.key \
  -p 5001:5000 \
  -v /srv/llm/models:/models:ro \
  -v /srv/llm/exl3.key:/keys/exl3.key:ro \
  -v /srv/llm/tabbyapi-server/config.yml:/app/config.yml:ro \
  -v /srv/llm/tabbyapi-server/api_tokens.yml:/app/api_tokens.yml:ro \
  -v exl3-triton-cache:/root/.triton \
  tabbyapi-exl3-twobox:latest
```

Then `curl http://localhost:5001/v1/chat/completions ...` as with any TabbyAPI server. The
front connects to the back on the first hop (it retries until the back is up), so either
node may start first.