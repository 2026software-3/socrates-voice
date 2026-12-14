# 語音節點映像：Rust 節點加 onnxruntime（動態載入）。模型檔不在映像裡，由 fetch-models.sh 放進 /models 卷。
# build context 是 node/：docker build -t socrates-voice-node node
FROM rust:1-slim-bookworm AS build
WORKDIR /node
COPY Cargo.toml Cargo.lock ./
# 先用空殼原始碼編譯依賴，讓這一層在 Cargo.toml／Cargo.lock 沒變時可被快取
RUN mkdir src \
    && echo "fn main() {}" > src/main.rs \
    && touch src/lib.rs \
    && cargo build --release --locked \
    && rm -rf src
COPY src ./src
RUN touch src/main.rs src/lib.rs \
    && cargo build --release --locked \
    && chmod 0755 target/release/socrates-voice-node

# 獨立 stage 下載並驗證 libonnxruntime.so（distroless 執行層沒有 shell、curl 與 unzip）。
FROM debian:bookworm-slim AS ort
# 從 PyPI 官方 wheel 取出 libonnxruntime.so（microsoft/onnxruntime GitHub releases 曾因下架回 404，
# PyPI wheel 具固定 SHA256 校驗且相容 Debian bookworm glibc 2.36）。
ARG ORT_VERSION=1.24.4
ARG ORT_WHEEL_URL=https://files.pythonhosted.org/packages/6d/ab/5b68110e0460d73fad814d5bd11c7b1ddcce5c37b10177eb264d6a36e331/onnxruntime-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
ARG ORT_WHEEL_SHA256=0d640eb9f3782689b55cfa715094474cd5662f2f137be6a6f847a594b6e9705c
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && curl -fsSL "${ORT_WHEEL_URL}" -o /tmp/ort.whl \
    && echo "${ORT_WHEEL_SHA256}  /tmp/ort.whl" | sha256sum -c - \
    && mkdir -p /opt/ort \
    && unzip -j /tmp/ort.whl \
       "onnxruntime/capi/libonnxruntime.so.${ORT_VERSION}" \
       "onnxruntime/capi/libonnxruntime_providers_shared.so" \
       -d /opt/ort \
    && chmod 0755 /opt/ort \
    && chmod 0644 "/opt/ort/libonnxruntime.so.${ORT_VERSION}" /opt/ort/libonnxruntime_providers_shared.so \
    && ln -sf "libonnxruntime.so.${ORT_VERSION}" /opt/ort/libonnxruntime.so.1 \
    && ln -sf "libonnxruntime.so.${ORT_VERSION}" /opt/ort/libonnxruntime.so \
    && rm -f /tmp/ort.whl

# distroless cc-debian12:nonroot：沒有 shell 與套件管理工具；libonnxruntime 需要 glibc 2.36、libstdc++6、libgcc_s1。
FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=ort /opt/ort/ /usr/local/lib/
COPY --from=build /node/target/release/socrates-voice-node /usr/local/bin/socrates-voice-node
USER nonroot:nonroot
ENV LISTEN=0.0.0.0:8300 \
    LD_LIBRARY_PATH=/usr/local/lib \
    ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    VAD_MODEL=/models/silero_vad.onnx \
    TURN_MODEL=/models/smart-turn-v3.2-cpu.onnx
EXPOSE 8300
ENTRYPOINT ["/usr/local/bin/socrates-voice-node"]
