//! 純 Rust 語音偵測與輪次結束判斷（Silero VAD + Smart Turn v3.2 via `pykeio/ort`），
//! 以及僅在記憶體中組裝的 16 kHz WAV 編碼（不寫入磁碟，S-05.4）。

use std::{
    collections::VecDeque,
    f32::consts::PI,
    path::Path,
    sync::{Arc, Mutex},
};

use ndarray::{Array0, Array2, Array3, ArrayView3};
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};
use rustfft::{Fft, FftPlanner, num_complex::Complex};

pub const SAMPLE_RATE: usize = 16_000;
pub const VAD_CHUNK: usize = 512;
pub const VAD_CONTEXT: usize = 64;
pub const SMART_TURN_MAX_SAMPLES: usize = SAMPLE_RATE * 8;
/// 單輪錄音上限 60 秒（S-05.2），避免異常靜音一直佔用記憶體。
pub const MAX_UTTERANCE_SAMPLES: usize = SAMPLE_RATE * 60;

/// 語音活動偵測模型介面（測試時可替換為假實作，不需 ONNX 模型檔）。
pub trait VadModel: Send {
    fn speech_prob(&mut self, chunk_512: &[f32]) -> Result<f32, String>;
    fn reset(&mut self);
}

/// 輪次結束判斷模型介面（測試時可替換為假實作）。
pub trait TurnModel: Send + Sync {
    /// 回傳使用者是否已說完這輪的機率 `[0.0, 1.0]`。
    fn end_prob(&self, audio_16k: &[f32]) -> Result<f32, String>;
}

/// 載入 ONNX Runtime 動態函式庫。若未指定路徑，由 `ORT_DYLIB_PATH` 或系統預設路徑尋找。
pub fn init_ort_environment(dylib_path: Option<&str>) -> Result<Environment, String> {
    let builder = match dylib_path.map(str::trim).filter(|p| !p.is_empty()) {
        Some(path) => ort::init_from(Path::new(path)).map_err(|e| format!("{e}"))?,
        None => ort::init(),
    };
    builder.build().map_err(|e| format!("{e}"))
}

/// 共用的 Silero VAD v5 session 工廠：權重只載入一次，每場對話只持有輕量 RNN 狀態張量。
#[derive(Clone)]
pub struct OrtSileroVadFactory {
    session: Arc<Mutex<Session>>,
}

impl OrtSileroVadFactory {
    pub fn load(env: &Environment, model_path: &Path, threads: usize) -> Result<Self, String> {
        let sess = Session::builder(env)
            .map_err(|e| format!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("{e}"))?;
        Ok(Self {
            session: Arc::new(Mutex::new(sess)),
        })
    }

    pub fn new_stream(&self) -> OrtSileroVadStream {
        OrtSileroVadStream {
            session: self.session.clone(),
            state: Array3::zeros((2, 1, 128)),
            context: [0.0; VAD_CONTEXT],
            sr: Array0::from_elem((), SAMPLE_RATE as i64),
        }
    }
}

pub struct OrtSileroVadStream {
    session: Arc<Mutex<Session>>,
    state: Array3<f32>,
    context: [f32; VAD_CONTEXT],
    sr: Array0<i64>,
}

impl VadModel for OrtSileroVadStream {
    fn speech_prob(&mut self, chunk_512: &[f32]) -> Result<f32, String> {
        if chunk_512.len() != VAD_CHUNK {
            return Err(format!(
                "expected {VAD_CHUNK} samples, got {}",
                chunk_512.len()
            ));
        }
        let mut input = Vec::with_capacity(VAD_CONTEXT + VAD_CHUNK);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(chunk_512);
        let input_arr = Array2::from_shape_vec((1, VAD_CONTEXT + VAD_CHUNK), input)
            .map_err(|e| format!("{e}"))?;

        let (prob, next_state) = {
            let mut guard = self
                .session
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let outputs = guard
                .run(ort::inputs![
                    "input" => TensorRef::from_array_view(&input_arr).map_err(|e| format!("{e}"))?,
                    "state" => TensorRef::from_array_view(&self.state).map_err(|e| format!("{e}"))?,
                    "sr" => TensorRef::from_array_view(&self.sr).map_err(|e| format!("{e}"))?,
                ])
                .map_err(|e| format!("{e}"))?;
            let out_prob = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| format!("{e}"))?;
            let prob = *out_prob
                .as_slice()
                .and_then(|s| s.first())
                .ok_or_else(|| "missing VAD probability output".to_string())?;
            let next_state = outputs[1]
                .try_extract_array::<f32>()
                .map_err(|e| format!("{e}"))?
                .to_owned();
            (prob, next_state)
        };

        self.context
            .copy_from_slice(&chunk_512[VAD_CHUNK - VAD_CONTEXT..]);
        self.state = next_state
            .into_dimensionality::<ndarray::Ix3>()
            .map_err(|e| format!("{e}"))?;
        Ok(prob)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}

/// Whisper Slaney 80×201 mel filterbank + 400-pt FFT 特徵萃取，供 Smart Turn v3.2 ONNX 使用。
pub struct WhisperFeatureExtractor {
    mel_filters: Array2<f32>,
    hann_window: [f32; 400],
    fft: Arc<dyn Fft<f32>>,
}

impl Default for WhisperFeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperFeatureExtractor {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(400);
        let mut hann_window = [0.0f32; 400];
        for (n, slot) in hann_window.iter_mut().enumerate() {
            // 對齊 np.hanning(401)[:-1]
            let phase = 2.0 * f64::from(PI) * (n as f64) / 400.0;
            *slot = (0.5 - 0.5 * phase.cos()) as f32;
        }
        Self {
            mel_filters: build_whisper_mel_filters(SAMPLE_RATE, 400, 80),
            hann_window,
            fft,
        }
    }

    pub fn extract(&self, audio: &[f32]) -> Array3<f32> {
        let mut fixed = vec![0.0f32; SMART_TURN_MAX_SAMPLES];
        if audio.len() >= SMART_TURN_MAX_SAMPLES {
            let tail = &audio[audio.len() - SMART_TURN_MAX_SAMPLES..];
            for (dst, &src) in fixed.iter_mut().zip(tail) {
                *dst = src.clamp(-1.0, 1.0);
            }
        } else {
            let offset = SMART_TURN_MAX_SAMPLES - audio.len();
            for (dst, &src) in fixed[offset..].iter_mut().zip(audio) {
                *dst = src.clamp(-1.0, 1.0);
            }
        }

        // 雙端 200 點反射填補（與 WhisperFeatureExtractor 相同）
        let mut padded = vec![0.0f32; SMART_TURN_MAX_SAMPLES + 400];
        for i in 0..200 {
            padded[i] = fixed[200 - i];
        }
        padded[200..200 + SMART_TURN_MAX_SAMPLES].copy_from_slice(&fixed);
        for j in 1..=200 {
            padded[200 + SMART_TURN_MAX_SAMPLES + j - 1] = fixed[SMART_TURN_MAX_SAMPLES - 1 - j];
        }

        const N_FRAMES: usize = 800;
        const N_BINS: usize = 201;
        let mut power = Array2::<f32>::zeros((N_BINS, N_FRAMES));
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); 400];

        for frame_idx in 0..N_FRAMES {
            let start = frame_idx * 160;
            let frame = &padded[start..start + 400];
            for ((slot, &sample), &win) in buf.iter_mut().zip(frame).zip(&self.hann_window) {
                *slot = Complex::new(sample * win, 0.0);
            }
            self.fft.process(&mut buf);
            for (k, bin) in buf.iter().take(N_BINS).enumerate() {
                power[(k, frame_idx)] = bin.norm_sqr();
            }
        }

        let mel_spec = self.mel_filters.dot(&power);
        let mut features = Array3::<f32>::zeros((1, 80, N_FRAMES));
        let mut max_log = f32::NEG_INFINITY;
        for m in 0..80 {
            for t in 0..N_FRAMES {
                let lg = mel_spec[(m, t)].max(1e-10).log10();
                if lg > max_log {
                    max_log = lg;
                }
                features[(0, m, t)] = lg;
            }
        }
        let floor = max_log - 8.0;
        for v in &mut features {
            *v = ((*v).max(floor) + 4.0) / 4.0;
        }
        features
    }
}

fn build_whisper_mel_filters(sr: usize, n_fft: usize, n_mels: usize) -> Array2<f32> {
    let n_freqs = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (k as f64) * (sr as f64 / n_fft as f64))
        .collect();

    let n_edges = n_mels + 2;
    let max_mel = 45.245_640_471_924_965_f64;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let log_step = 6.4_f64.ln() / 27.0;

    let freqs: Vec<f64> = (0..n_edges)
        .map(|i| {
            let mel = max_mel * (i as f64) / ((n_edges - 1) as f64);
            if mel >= min_log_mel {
                min_log_hz * (log_step * (mel - min_log_mel)).exp()
            } else {
                mel * f_sp
            }
        })
        .collect();

    let mut weights = Array2::<f32>::zeros((n_mels, n_freqs));
    for m in 0..n_mels {
        let left = freqs[m];
        let center = freqs[m + 1];
        let right = freqs[m + 2];
        let slaney = 2.0 / (right - left);
        let d_left = center - left;
        let d_right = right - center;
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - left) / d_left;
            let upper = (right - f) / d_right;
            let w = lower.min(upper).max(0.0) * slaney;
            weights[(m, k)] = w as f32;
        }
    }
    weights
}

pub struct OrtSmartTurn {
    session: Mutex<Session>,
    extractor: WhisperFeatureExtractor,
}

impl OrtSmartTurn {
    pub fn load(env: &Environment, model_path: &Path, threads: usize) -> Result<Self, String> {
        let sess = Session::builder(env)
            .map_err(|e| format!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("{e}"))?;
        Ok(Self {
            session: Mutex::new(sess),
            extractor: WhisperFeatureExtractor::new(),
        })
    }

    pub fn predict_view(&self, feats: ArrayView3<'_, f32>) -> Result<f32, String> {
        let mut guard = self
            .session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let outputs = guard
            .run(ort::inputs![
                "input_features" => TensorRef::from_array_view(feats).map_err(|e| format!("{e}"))?,
            ])
            .map_err(|e| format!("{e}"))?;
        let arr = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| format!("{e}"))?;
        // smart-turn-v3.2-cpu.onnx 已經內含 Sigmoid，直接輸出 [0, 1] 機率。
        arr.as_slice()
            .and_then(|s| s.first().copied())
            .ok_or_else(|| "missing Smart Turn probability output".to_string())
    }
}

impl TurnModel for OrtSmartTurn {
    fn end_prob(&self, audio_16k: &[f32]) -> Result<f32, String> {
        let feats = self.extractor.extract(audio_16k);
        self.predict_view(feats.view())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    SpeechStarted { vad_prob: f32 },
    TurnStopped { valid: bool, audio: Vec<f32> },
}

#[derive(Debug, Clone, Copy)]
pub struct TurnDetectorConfig {
    pub vad_threshold: f32,
    pub vad_neg_threshold: f32,
    pub pre_speech_chunks: usize,
    pub min_speech_chunks: usize,
    pub smart_turn_threshold: f32,
    pub smart_check_chunks: usize,
    pub smart_recheck_chunks: usize,
    pub max_silence_chunks: usize,
    pub fixed_silence_chunks: usize,
}

impl Default for TurnDetectorConfig {
    fn default() -> Self {
        Self {
            vad_threshold: 0.5,
            vad_neg_threshold: 0.35,
            pre_speech_chunks: 6,
            // 約 96 ms：短答（「對」「嗯」）也要送辨識，沒有內容的雜音由辨識的空結果擋掉
            // （瀏覽器會收到 `socrates.turn.discarded`），不在這裡先丟掉學生真正說的話。
            min_speech_chunks: 3,
            smart_turn_threshold: 0.7,
            smart_check_chunks: 31,   // ~1000 ms
            smart_recheck_chunks: 9,  // ~288 ms
            max_silence_chunks: 75,   // ~2400 ms，Smart Turn 一直說還沒講完也收尾
            fixed_silence_chunks: 31, // ~1000 ms（沒載入 Smart Turn 時）
        }
    }
}

/// 結合 Silero VAD 遲滯偵測與 Smart Turn v3（或固定靜音門檻）的輪次狀態機。
pub struct TurnDetector {
    /// 推論期間會暫時移到阻塞執行緒，所以這裡可能是 `None`（見 `feed_samples`）。
    vad: Option<Box<dyn VadModel>>,
    turn_model: Option<Arc<dyn TurnModel>>,
    cfg: TurnDetectorConfig,
    remainder: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    is_speech_active: bool,
    in_turn: bool,
    speech_chunks: usize,
    silence_chunks: usize,
    next_smart_check: usize,
    turn_samples: Vec<f32>,
}

impl TurnDetector {
    pub fn new(
        vad: Box<dyn VadModel>,
        turn_model: Option<Arc<dyn TurnModel>>,
        cfg: TurnDetectorConfig,
    ) -> Self {
        Self {
            vad: Some(vad),
            turn_model,
            cfg,
            remainder: Vec::new(),
            pre_roll: VecDeque::with_capacity(cfg.pre_speech_chunks),
            is_speech_active: false,
            in_turn: false,
            speech_chunks: 0,
            silence_chunks: 0,
            next_smart_check: cfg.smart_check_chunks,
            turn_samples: Vec::new(),
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.in_turn
    }

    pub async fn feed_pcm16_le(&mut self, pcm_le: &[u8]) -> Result<Vec<TurnEvent>, String> {
        let mut samples = Vec::with_capacity(pcm_le.len() / 2);
        for &pair in pcm_le.as_chunks::<2>().0 {
            let s = i16::from_le_bytes(pair);
            samples.push(f32::from(s) / 32768.0);
        }
        self.feed_samples(&samples).await
    }

    pub async fn feed_samples(&mut self, samples: &[f32]) -> Result<Vec<TurnEvent>, String> {
        self.remainder.extend_from_slice(samples);
        let complete = self.remainder.len() / VAD_CHUNK * VAD_CHUNK;
        if complete == 0 {
            return Ok(Vec::new());
        }
        let chunks: Vec<Vec<f32>> = self.remainder[..complete]
            .as_chunks::<VAD_CHUNK>()
            .0
            .iter()
            .map(|chunk| chunk.to_vec())
            .collect();
        self.remainder.drain(..complete);

        // 語音活動偵測的推論是 CPU 密集工作：整批丟到阻塞執行緒跑，不佔住非同步工作執行緒，
        // 其他場次的 WebSocket 讀寫與逾時計時才不會被拖慢。每次呼叫的批次大小由訊框上限決定，有界。
        let mut vad = self.vad.take().ok_or("voice activity model unavailable")?;
        let (vad, chunks, probs) = tokio::task::spawn_blocking(move || {
            let probs: Result<Vec<f32>, String> =
                chunks.iter().map(|chunk| vad.speech_prob(chunk)).collect();
            (vad, chunks, probs)
        })
        .await
        .map_err(|e| format!("vad worker failed: {e}"))?;
        self.vad = Some(vad);
        let probs = probs?;

        let mut events = Vec::new();
        for (chunk, prob) in chunks.into_iter().zip(probs) {
            if self.is_speech_active {
                if prob < self.cfg.vad_neg_threshold {
                    self.is_speech_active = false;
                }
            } else if prob >= self.cfg.vad_threshold {
                self.is_speech_active = true;
            }

            if !self.in_turn {
                if self.pre_roll.len() == self.cfg.pre_speech_chunks {
                    self.pre_roll.pop_front();
                }
                self.pre_roll.push_back(chunk);
                if self.is_speech_active {
                    self.in_turn = true;
                    self.speech_chunks = 1;
                    self.silence_chunks = 0;
                    self.next_smart_check = self.cfg.smart_check_chunks;
                    self.turn_samples.clear();
                    for pre in self.pre_roll.drain(..) {
                        self.turn_samples.extend_from_slice(&pre);
                    }
                    events.push(TurnEvent::SpeechStarted { vad_prob: prob });
                }
            } else {
                self.turn_samples.extend_from_slice(&chunk);
                if self.turn_samples.len() >= MAX_UTTERANCE_SAMPLES {
                    events.push(self.emit_turn_stopped());
                    continue;
                }
                if self.is_speech_active {
                    self.speech_chunks += 1;
                    self.silence_chunks = 0;
                    self.next_smart_check = self.cfg.smart_check_chunks;
                } else {
                    self.silence_chunks += 1;
                    if let Some(turn_model) = &self.turn_model {
                        if self.silence_chunks >= self.cfg.max_silence_chunks {
                            events.push(self.emit_turn_stopped());
                        } else if self.speech_chunks >= self.cfg.min_speech_chunks
                            && self.silence_chunks >= self.next_smart_check
                        {
                            let audio_tail_start = self
                                .turn_samples
                                .len()
                                .saturating_sub(SMART_TURN_MAX_SAMPLES);
                            let snippet = self.turn_samples[audio_tail_start..].to_vec();
                            let model = turn_model.clone();
                            let prob =
                                tokio::task::spawn_blocking(move || model.end_prob(&snippet))
                                    .await
                                    .map_err(|e| format!("smart turn worker failed: {e}"))??;
                            if prob >= self.cfg.smart_turn_threshold {
                                events.push(self.emit_turn_stopped());
                            } else {
                                self.next_smart_check += self.cfg.smart_recheck_chunks;
                            }
                        }
                    } else if self.silence_chunks >= self.cfg.fixed_silence_chunks {
                        events.push(self.emit_turn_stopped());
                    }
                }
            }
        }

        Ok(events)
    }

    fn emit_turn_stopped(&mut self) -> TurnEvent {
        let valid = self.speech_chunks >= self.cfg.min_speech_chunks;
        let audio = std::mem::take(&mut self.turn_samples);
        self.in_turn = false;
        self.is_speech_active = false;
        self.speech_chunks = 0;
        self.silence_chunks = 0;
        self.pre_roll.clear();
        if let Some(vad) = self.vad.as_mut() {
            vad.reset();
        }
        TurnEvent::TurnStopped { valid, audio }
    }
}

/// 僅在記憶體中組裝 16 kHz 單聲道 16-bit PCM WAV，用於送交 HTTP Whisper 服務。
pub fn encode_wav_16k_mono(samples: &[f32]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36_u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&(SAMPLE_RATE as u32).to_le_bytes());
    out.extend_from_slice(&((SAMPLE_RATE * 2) as u32).to_le_bytes()); // byte rate
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0 - 1.0 / 32768.0) * 32768.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct ScriptedVad {
        probs: VecDeque<f32>,
    }

    impl ScriptedVad {
        fn new(probs: impl IntoIterator<Item = f32>) -> Self {
            Self {
                probs: probs.into_iter().collect(),
            }
        }
    }

    impl VadModel for ScriptedVad {
        fn speech_prob(&mut self, _chunk_512: &[f32]) -> Result<f32, String> {
            Ok(self.probs.pop_front().unwrap_or(0.0))
        }

        fn reset(&mut self) {}
    }

    struct ScriptedTurn {
        probs: Mutex<VecDeque<f32>>,
        calls: AtomicUsize,
    }

    impl ScriptedTurn {
        fn new(probs: impl IntoIterator<Item = f32>) -> Arc<Self> {
            Arc::new(Self {
                probs: Mutex::new(probs.into_iter().collect()),
                calls: AtomicUsize::new(0),
            })
        }
    }

    impl TurnModel for ScriptedTurn {
        fn end_prob(&self, _audio_16k: &[f32]) -> Result<f32, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.probs.lock().unwrap().pop_front().unwrap_or(1.0))
        }
    }

    #[test]
    fn mel_extractor_produces_80x800_finite_features() {
        let ext = WhisperFeatureExtractor::new();
        assert_eq!(ext.mel_filters.dim(), (80, 201));
        assert!(ext.mel_filters.iter().all(|v| v.is_finite() && *v >= 0.0));

        let sine: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.4)
            .collect();
        let feats = ext.extract(&sine);
        assert_eq!(feats.dim(), (1, 80, 800));
        assert!(feats.iter().all(|v| v.is_finite()));
        let silence = ext.extract(&[]);
        assert_eq!(silence.dim(), (1, 80, 800));
        assert!(silence.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn wav_encoder_writes_valid_16khz_mono_header() {
        let wav = encode_wav_16k_mono(&[0.0, 0.5, -0.5]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        assert_eq!(wav.len(), 50);
    }

    fn stopped(events: Vec<TurnEvent>) -> Option<(bool, Vec<f32>)> {
        events.into_iter().find_map(|e| match e {
            TurnEvent::TurnStopped { valid, audio } => Some((valid, audio)),
            _ => None,
        })
    }

    /// 6 塊語音（約 190 ms）接著 `silence` 塊靜音，逐塊餵進預設設定的偵測器，回傳第幾塊靜音時輪次結束。
    async fn silence_chunks_until_stop(turn: Arc<ScriptedTurn>, silence: usize) -> Option<usize> {
        let mut probs = vec![0.9; 6];
        probs.extend(vec![0.1; silence]);
        let mut det = TurnDetector::new(
            Box::new(ScriptedVad::new(probs)),
            Some(turn),
            TurnDetectorConfig::default(),
        );
        for i in 0..6 + silence {
            let events = det.feed_samples(&vec![0.1f32; VAD_CHUNK]).await.unwrap();
            if stopped(events).is_some() {
                return Some(i + 1 - 6);
            }
        }
        None
    }

    #[tokio::test]
    async fn smart_turn_commits_on_a_recheck_and_falls_back_to_max_silence() {
        let mut probs = vec![0.0; 8];
        probs.extend(vec![0.9; 6]); // speech
        probs.extend(vec![0.1; 31]); // ~1000 ms silence -> smart_check #1 (incomplete 0.2)
        probs.extend(vec![0.1; 9]); // ~1280 ms silence -> smart_check #2 (complete 0.85)
        let turn = ScriptedTurn::new([0.2, 0.85]);
        let mut det = TurnDetector::new(
            Box::new(ScriptedVad::new(probs)),
            Some(turn.clone()),
            TurnDetectorConfig::default(),
        );

        let chunk = vec![0.1f32; VAD_CHUNK * 54];
        let evs = det.feed_samples(&chunk).await.unwrap();
        assert!(matches!(evs.first(), Some(TurnEvent::SpeechStarted { .. })));
        let stopped = stopped(evs).expect("turn should stop");
        assert!(stopped.0);
        // 5 塊 pre-roll + 6 塊語音 + 40 塊靜音 = 51 * 512 樣本
        assert_eq!(stopped.1.len(), 51 * VAD_CHUNK);
        assert_eq!(turn.calls.load(Ordering::Relaxed), 2);
        assert!(!det.is_speaking());
    }

    /// 學生停頓想一下就被當成講完，是最常見的抱怨（原本 288 ms 就問）。
    /// Smart Turn 再有把握，也要先等滿約 1000 ms 的靜音才問它。
    #[tokio::test]
    async fn does_not_even_ask_whether_the_turn_ended_before_1000_ms_of_silence() {
        let turn = ScriptedTurn::new([]); // 一律回答「講完了」
        assert_eq!(silence_chunks_until_stop(turn.clone(), 30).await, None);
        assert_eq!(turn.calls.load(Ordering::Relaxed), 0);
        assert_eq!(silence_chunks_until_stop(turn.clone(), 31).await, Some(31));
        assert_eq!(turn.calls.load(Ordering::Relaxed), 1);
    }

    /// 機率要到 0.7 才算講完：0.65 不收尾，等下一次複查的 0.75 才收尾。
    #[tokio::test]
    async fn only_commits_when_smart_turn_is_at_least_70_percent_sure() {
        assert_eq!(
            silence_chunks_until_stop(ScriptedTurn::new([0.65, 0.75]), 40).await,
            Some(40)
        );
        assert_eq!(
            silence_chunks_until_stop(ScriptedTurn::new([0.65, 0.65, 0.65]), 49).await,
            None
        );
    }

    #[tokio::test]
    async fn ends_the_turn_after_the_maximum_silence_even_if_smart_turn_keeps_saying_not_yet() {
        let not_yet = || ScriptedTurn::new(vec![0.1; 20]);
        assert_eq!(silence_chunks_until_stop(not_yet(), 74).await, None);
        assert_eq!(silence_chunks_until_stop(not_yet(), 75).await, Some(75));
    }

    #[tokio::test]
    async fn short_noise_click_is_marked_invalid_when_below_min_speech_chunks() {
        let mut probs = vec![0.9, 0.9]; // 2 chunks < 5
        probs.extend(vec![0.0; 31]);
        let mut det = TurnDetector::new(
            Box::new(ScriptedVad::new(probs)),
            None,
            TurnDetectorConfig::default(),
        );
        let evs = det.feed_samples(&vec![0.05; VAD_CHUNK * 33]).await.unwrap();
        let valid = evs
            .into_iter()
            .find_map(|e| match e {
                TurnEvent::TurnStopped { valid, .. } => Some(valid),
                _ => None,
            })
            .unwrap();
        assert!(!valid);
    }
}
