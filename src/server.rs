//! OpenAI-Compatible HTTP & SSE Inference Server (`axum 0.8`)
//!
//! Backend-agnostic server exposing:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (`stream: true` SSE and `stream: false` JSON, including
//!   `enable_thinking`, `chat_template_kwargs.enable_thinking`, `usage`, and `timings`)

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const DEFAULT_MAX_TOKENS: usize = 1024;
const DEFAULT_TEMPERATURE: f32 = 0.0;
const DEFAULT_TOP_P: f32 = 1.0;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// Backend-Agnostic Inference Interface
// =============================================================================

/// Normalized generation request handed from the HTTP layer to an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenRequest {
    pub messages: Vec<(String, String)>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub enable_thinking: bool,
    pub use_dflash: bool,
}

/// Incremental text / stats chunk streamed from an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenChunk {
    pub text: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tok_per_sec: f64,
}

/// Pluggable inference backend trait so `main.rs` can wire `PupEngine` into `server.rs`
/// with zero circular dependencies.
pub trait InferenceBackend: Send + Sync + 'static {
    fn model_id(&self) -> &str;
    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()>;
}

// =============================================================================
// OpenAI Request & Response Wire Types
// =============================================================================

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageIn>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    use_dflash: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatMessageIn {
    role: String,
    #[serde(default)]
    content: MessageContent,
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
enum MessageContent {
    #[default]
    Null,
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

impl MessageContent {
    fn into_text(self) -> String {
        match self {
            MessageContent::Null => String::new(),
            MessageContent::Text(s) => s,
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if (p.kind.is_empty() || p.kind == "text")
                        && let Some(t) = p.text
                    {
                        out.push_str(&t);
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct Timings {
    prompt_tokens: usize,
    completion_tokens: usize,
    predicted_per_second: f64,
    elapsed_ms: f64,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatMessageOut,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct ChatMessageOut {
    role: &'static str,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<Timings>,
}

#[derive(Debug, Serialize)]
struct ChatChunkChoice {
    index: usize,
    delta: ChatDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

// =============================================================================
// Router & Handlers
// =============================================================================

#[derive(Clone)]
struct ServerState {
    backend: Arc<dyn InferenceBackend>,
    started_unix: u64,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_completion_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-pups-{}-{seq}", unix_timestamp())
}

fn error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
        }
    });
    (status, Json(body)).into_response()
}

/// Build the OpenAI-compatible `axum::Router` (useful for tests or custom listeners).
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    let state = ServerState {
        backend,
        started_unix: unix_timestamp(),
    };
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .with_state(state)
}

/// Bind `addr` (e.g. `"127.0.0.1:8080"` or `"0.0.0.0:8000"`) and serve the OpenAI-compatible API.
pub async fn serve_openai(addr: &str, backend: Arc<dyn InferenceBackend>) -> Result<()> {
    let app = build_router(backend);
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("Failed to bind OpenAI HTTP server on '{addr}'"))?;
    axum::serve(listener, app)
        .await
        .context("OpenAI HTTP server exited with error")?;
    Ok(())
}

async fn handle_health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn handle_models(State(state): State<ServerState>) -> Json<Value> {
    let model_id = state.backend.model_id();
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": state.started_unix,
                "owned_by": "pups-metal"
            }
        ]
    }))
}

async fn handle_chat_completions(
    State(state): State<ServerState>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());

    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
        .unwrap_or(false);

    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .max(1);

    let messages: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content.into_text()))
        .collect();

    let gen_req = GenRequest {
        messages,
        max_tokens,
        temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        enable_thinking,
        use_dflash: req.use_dflash.unwrap_or(true),
    };

    let req_id = next_completion_id();
    let created = unix_timestamp();
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();

    tokio::task::spawn_blocking(move || {
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if is_stream {
        struct SseState {
            rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
            req_id: String,
            created: u64,
            model: String,
            include_usage: bool,
            t0: Instant,
            sent_role: bool,
            done: bool,
        }

        let init = SseState {
            rx,
            req_id,
            created,
            model: model_name,
            include_usage,
            t0,
            sent_role: false,
            done: false,
        };

        let sse_stream = stream::unfold(init, |mut st| async move {
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(Ok(chunk)) => {
                    let role = if !st.sent_role {
                        st.sent_role = true;
                        Some("assistant")
                    } else {
                        None
                    };
                    let content = if chunk.text.is_empty() && chunk.finish_reason.is_some() {
                        None
                    } else {
                        Some(chunk.text)
                    };
                    let is_final = chunk.finish_reason.is_some();
                    let usage = if is_final && st.include_usage {
                        Some(Usage {
                            prompt_tokens: chunk.prompt_tokens,
                            completion_tokens: chunk.completion_tokens,
                            total_tokens: chunk.prompt_tokens + chunk.completion_tokens,
                        })
                    } else {
                        None
                    };
                    let timings = if is_final {
                        Some(Timings {
                            prompt_tokens: chunk.prompt_tokens,
                            completion_tokens: chunk.completion_tokens,
                            predicted_per_second: chunk.tok_per_sec,
                            elapsed_ms: st.t0.elapsed().as_secs_f64() * 1000.0,
                        })
                    } else {
                        None
                    };

                    let payload = ChatCompletionChunk {
                        id: st.req_id.clone(),
                        object: "chat.completion.chunk",
                        created: st.created,
                        model: st.model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta { role, content },
                            finish_reason: chunk.finish_reason,
                        }],
                        usage,
                        timings,
                    };
                    let data = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
                    Some((Ok::<Event, Infallible>(Event::default().data(data)), st))
                }
                Some(Err(err)) => {
                    st.done = true;
                    let data = json!({
                        "error": {
                            "message": format!("{err:#}"),
                            "type": "server_error",
                        }
                    })
                    .to_string();
                    Some((Ok::<Event, Infallible>(Event::default().data(data)), st))
                }
                None => {
                    st.done = true;
                    Some((Ok::<Event, Infallible>(Event::default().data("[DONE]")), st))
                }
            }
        });

        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut tok_per_sec = 0.0f64;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    full_text.push_str(&chunk.text);
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                    if chunk.tok_per_sec > 0.0 {
                        tok_per_sec = chunk.tok_per_sec;
                    }
                }
                Err(err) => {
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        format!("{err:#}"),
                    );
                }
            }
        }

        let elapsed_s = t0.elapsed().as_secs_f64();
        if tok_per_sec <= 0.0 && completion_tokens > 0 && elapsed_s > 0.0 {
            tok_per_sec = completion_tokens as f64 / elapsed_s;
        }

        let resp = ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessageOut {
                    role: "assistant",
                    content: full_text,
                },
                finish_reason: finish_reason.unwrap_or_else(|| "stop".to_string()),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            timings: Timings {
                prompt_tokens,
                completion_tokens,
                predicted_per_second: tok_per_sec,
                elapsed_ms: elapsed_s * 1000.0,
            },
        };
        Json(resp).into_response()
    }
}
