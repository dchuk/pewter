//! Lightweight zero-bloat process manager + HTTP/1.1 & SSE streaming client for `pewter serve`.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::types::{PresetsCatalog, TelemetrySnapshot};

const MAX_LOG_LINES: usize = 80;

/// Discover the `pewter` CLI binary (preferring a sibling binary next to `pewter-gui`).
pub fn discover_pewter_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("pewter");
            if sibling.is_file() {
                return sibling;
            }
        }
    }
    for cand in [
        PathBuf::from("target/release/pewter"),
        PathBuf::from("target/debug/pewter"),
        PathBuf::from("../target/release/pewter"),
    ] {
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("pewter")
}

/// Query `pewter presets --json` to populate the hardware-calibrated model/preset cards.
pub fn load_presets_catalog(pewter_bin: &Path) -> Result<PresetsCatalog> {
    let out = Command::new(pewter_bin)
        .args(["presets", "--json"])
        .output()
        .with_context(|| format!("Failed to invoke `{}` presets --json", pewter_bin.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("`pewter presets --json` exited with {}: {}", out.status, stderr.trim());
    }
    let cat: PresetsCatalog =
        serde_json::from_slice(&out.stdout).context("Failed to parse `pewter presets --json`")?;
    Ok(cat)
}

/// Managed `pewter serve` child process with captured stderr logs and clean Drop shutdown.
pub struct ManagedServer {
    child: Child,
    pub logs: Arc<Mutex<VecDeque<String>>>,
}

impl ManagedServer {
    pub fn spawn(
        pewter_bin: &Path,
        preset_flag: &str,
        addr: &str,
        max_seq: usize,
        think_leash: bool,
    ) -> Result<Self> {
        let mut cmd = Command::new(pewter_bin);
        cmd.arg("serve")
            .arg(preset_flag)
            .arg("--addr")
            .arg(addr)
            .arg("--max-seq")
            .arg(max_seq.to_string());
        if think_leash {
            cmd.arg("--think-leash");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn `{} serve {preset_flag} --addr {addr}`",
                pewter_bin.display()
            )
        })?;

        let logs: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)));
        if let Some(stderr) = child.stderr.take() {
            let log_ref = Arc::clone(&logs);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim().to_string();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut g) = log_ref.lock() {
                        if g.len() >= MAX_LOG_LINES {
                            g.pop_front();
                        }
                        g.push_back(trimmed);
                    }
                }
            });
        }
        if let Some(stdout) = child.stdout.take() {
            let log_ref = Arc::clone(&logs);
            thread::spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim().to_string();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut g) = log_ref.lock() {
                        if g.len() >= MAX_LOG_LINES {
                            g.pop_front();
                        }
                        g.push_back(trimmed);
                    }
                }
            });
        }

        Ok(Self { child, logs })
    }

    pub fn is_exited(&mut self) -> Option<String> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(format!("Server exited ({status})")),
            Ok(None) => None,
            Err(e) => Some(format!("Server check error: {e}")),
        }
    }

    pub fn recent_logs(&self, max_n: usize) -> Vec<String> {
        let Ok(g) = self.logs.lock() else {
            return Vec::new();
        };
        g.iter()
            .rev()
            .take(max_n)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }

    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Live completion state of a background [`ManagedDownload`] process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadOutcome {
    Running,
    Succeeded,
    Failed(String),
}

/// Managed `pewter download <preset_slug>` child process that captures live stdout/stderr
/// progress lines (including `\r`-delimited `hf download` progress bars) and terminates
/// cleanly on Drop.
pub struct ManagedDownload {
    child: Child,
    pub preset_slug: String,
    pub logs: Arc<Mutex<VecDeque<String>>>,
}

impl ManagedDownload {
    pub fn spawn(pewter_bin: &Path, preset_slug: &str) -> Result<Self> {
        let mut cmd = Command::new(pewter_bin);
        cmd.arg("download")
            .arg(preset_slug)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn `{} download {preset_slug}`",
                pewter_bin.display()
            )
        })?;

        let logs: Arc<Mutex<VecDeque<String>>> =
            Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)));

        if let Some(stdout) = child.stdout.take() {
            let log_ref = Arc::clone(&logs);
            thread::spawn(move || pump_progress_lines(stdout, log_ref));
        }
        if let Some(stderr) = child.stderr.take() {
            let log_ref = Arc::clone(&logs);
            thread::spawn(move || pump_progress_lines(stderr, log_ref));
        }

        Ok(Self {
            child,
            preset_slug: preset_slug.to_string(),
            logs,
        })
    }

    pub fn poll(&mut self) -> DownloadOutcome {
        match self.child.try_wait() {
            Ok(None) => DownloadOutcome::Running,
            Ok(Some(status)) if status.success() => DownloadOutcome::Succeeded,
            Ok(Some(status)) => DownloadOutcome::Failed(format!("Download exited ({status})")),
            Err(e) => DownloadOutcome::Failed(format!("Download check error: {e}")),
        }
    }

    pub fn recent_logs(&self, max_n: usize) -> Vec<String> {
        let Ok(g) = self.logs.lock() else {
            return Vec::new();
        };
        g.iter()
            .rev()
            .take(max_n)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }

    pub fn cancel(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedDownload {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Strip basic ANSI CSI escape sequences so progress bars render cleanly in plain GUI text rows.
fn strip_ansi_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for nc in chars.by_ref() {
                    if ('@'..='~').contains(&nc) {
                        break;
                    }
                }
            }
            continue;
        }
        if !c.is_control() || c == '\t' {
            out.push(c);
        }
    }
    out
}

/// Pump stdout/stderr from `pewter download`, splitting on both `\n` and `\r` so
/// carriage-return progress bars update smoothly without waiting for newlines.
fn pump_progress_lines<R: Read>(mut reader: R, logs: Arc<Mutex<VecDeque<String>>>) {
    let mut chunk = [0u8; 1024];
    let mut pending = Vec::<u8>::new();
    let mut last_was_cr = false;

    let push_line = |raw: &[u8], replace_tail: bool, logs: &Arc<Mutex<VecDeque<String>>>| {
        let cleaned = strip_ansi_escapes(&String::from_utf8_lossy(raw))
            .trim()
            .to_string();
        if cleaned.is_empty() {
            return;
        }
        if let Ok(mut g) = logs.lock() {
            if replace_tail && !g.is_empty() {
                if let Some(back) = g.back_mut() {
                    *back = cleaned;
                    return;
                }
            }
            if g.len() >= MAX_LOG_LINES {
                g.pop_front();
            }
            g.push_back(cleaned);
        }
    };

    loop {
        match reader.read(&mut chunk) {
            Ok(0) => {
                if !pending.is_empty() {
                    push_line(&pending, last_was_cr, &logs);
                }
                break;
            }
            Ok(n) => {
                for &b in &chunk[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !pending.is_empty() {
                            push_line(&pending, last_was_cr, &logs);
                            pending.clear();
                        }
                        last_was_cr = b == b'\r';
                    } else {
                        pending.push(b);
                    }
                }
            }
            Err(_) => break,
        }
    }
}

/// Normalize `"0.0.0.0:8080"` -> `"127.0.0.1:8080"` for local client requests.
pub fn connect_host_port(bind_addr: &str) -> String {
    let trimmed = bind_addr
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if let Some(rest) = trimmed.strip_prefix("0.0.0.0:") {
        format!("127.0.0.1:{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("[::]:") {
        format!("127.0.0.1:{rest}")
    } else {
        trimmed.to_string()
    }
}

/// Fetch live `/v1/metrics` JSON snapshot from a running `pewter serve` instance.
pub fn fetch_metrics(bind_addr: &str) -> Result<TelemetrySnapshot> {
    let host_port = connect_host_port(bind_addr);
    let mut stream = TcpStream::connect(&host_port)
        .with_context(|| format!("Cannot connect to {host_port}"))?;
    stream.set_read_timeout(Some(Duration::from_millis(800)))?;
    stream.set_write_timeout(Some(Duration::from_millis(800)))?;

    let req = format!(
        "GET /v1/metrics HTTP/1.1\r\nHost: {host_port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let (status, headers, body) = split_http_response(&raw)?;
    if status != 200 {
        bail!("GET /v1/metrics returned HTTP {status}");
    }
    let decoded = if is_chunked(&headers) {
        decode_chunked_body(body)?
    } else {
        body.to_vec()
    };
    let snap: TelemetrySnapshot =
        serde_json::from_slice(&decoded).context("Failed to parse /v1/metrics JSON")?;
    Ok(snap)
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        tok_per_sec: Option<f64>,
        completion_tokens: Option<usize>,
    },
    Error(String),
}

/// Stream a multi-turn OpenAI `/v1/chat/completions` request (`stream: true`) with live SSE deltas.
pub fn stream_chat_completion(
    bind_addr: &str,
    messages: &[(String, String)],
    enable_thinking: bool,
    think_leash: bool,
    cancel: Arc<AtomicBool>,
    mut on_event: impl FnMut(StreamEvent),
) {
    if let Err(err) = stream_chat_inner(
        bind_addr,
        messages,
        enable_thinking,
        think_leash,
        cancel,
        &mut on_event,
    ) {
        on_event(StreamEvent::Error(format!("{err:#}")));
    }
}

fn stream_chat_inner(
    bind_addr: &str,
    messages: &[(String, String)],
    enable_thinking: bool,
    think_leash: bool,
    cancel: Arc<AtomicBool>,
    on_event: &mut impl FnMut(StreamEvent),
) -> Result<()> {
    let host_port = connect_host_port(bind_addr);
    let mut stream = TcpStream::connect(&host_port)
        .with_context(|| format!("Cannot reach pewter server at {host_port}"))?;
    stream.set_read_timeout(Some(Duration::from_millis(250)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let msg_json: Vec<Value> = messages
        .iter()
        .map(|(role, content)| json!({ "role": role, "content": content }))
        .collect();
    let payload = json!({
        "messages": msg_json,
        "stream": true,
        "stream_options": { "include_usage": true },
        "max_tokens": 2048,
        "temperature": 0.0,
        "enable_thinking": enable_thinking,
        "think_leash": think_leash,
    });
    let body_bytes = serde_json::to_vec(&payload)?;

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.write_all(&body_bytes)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    loop {
        if cancel.load(Ordering::Acquire) {
            on_event(StreamEvent::Done {
                tok_per_sec: None,
                completion_tokens: None,
            });
            return Ok(());
        }
        match reader.read_line(&mut status_line) {
            Ok(0) => bail!("Server closed connection before HTTP status"),
            Ok(_) => break,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }

    let status_code = parse_status_code(&status_line)?;
    let mut chunked = false;
    loop {
        let mut hline = String::new();
        match reader.read_line(&mut hline) {
            Ok(0) => break,
            Ok(_) => {
                let t = hline.trim();
                if t.is_empty() {
                    break;
                }
                if t.to_ascii_lowercase().starts_with("transfer-encoding:")
                    && t.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }

    if status_code != 200 {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        bail!("HTTP {status_code}: {}", err_body.trim());
    }

    let mut last_tps: Option<f64> = None;
    let mut last_comp_toks: Option<usize> = None;
    let mut sse_buf = String::new();

    let mut process_sse_text = |text: &str, on_ev: &mut dyn FnMut(StreamEvent)| -> bool {
        sse_buf.push_str(text);
        while let Some(nl) = sse_buf.find('\n') {
            let line = sse_buf[..nl].trim_end_matches('\r').to_string();
            sse_buf.drain(..=nl);
            if let Some(data) = line.strip_prefix("data:") {
                let data = data.trim();
                if data == "[DONE]" {
                    return true;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(err) = v.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str()) {
                        on_ev(StreamEvent::Error(err.to_string()));
                        return true;
                    }
                    if let Some(timings) = v.get("timings") {
                        if let Some(tps) = timings.get("predicted_per_second").and_then(|x| x.as_f64()) {
                            last_tps = Some(tps);
                        }
                        if let Some(ct) = timings.get("completion_tokens").and_then(|x| x.as_u64()) {
                            last_comp_toks = Some(ct as usize);
                        }
                    }
                    if let Some(usage) = v.get("usage")
                        && let Some(ct) = usage.get("completion_tokens").and_then(|x| x.as_u64())
                    {
                        last_comp_toks = Some(ct as usize);
                    }
                    if let Some(delta) = v
                        .get("choices")
                        .and_then(|c| c.get(0))
                        .and_then(|c0| c0.get("delta"))
                    {
                        if let Some(rc) = delta.get("reasoning_content").and_then(|x| x.as_str())
                            && !rc.is_empty()
                        {
                            on_ev(StreamEvent::Delta(rc.to_string()));
                        }
                        if let Some(ct) = delta.get("content").and_then(|x| x.as_str())
                            && !ct.is_empty()
                        {
                            on_ev(StreamEvent::Delta(ct.to_string()));
                        }
                    }
                }
            }
        }
        false
    };

    if chunked {
        loop {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            let mut size_line = String::new();
            match reader.read_line(&mut size_line) {
                Ok(0) => break,
                Ok(_) => {
                    let hex_str = size_line.trim().split(';').next().unwrap_or("");
                    if hex_str.is_empty() {
                        continue;
                    }
                    let Ok(chunk_len) = usize::from_str_radix(hex_str, 16) else {
                        break;
                    };
                    if chunk_len == 0 {
                        break;
                    }
                    let mut buf = vec![0u8; chunk_len];
                    let mut got = 0usize;
                    while got < chunk_len {
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        match reader.read(&mut buf[got..]) {
                            Ok(0) => break,
                            Ok(n) => got += n,
                            Err(e)
                                if e.kind() == std::io::ErrorKind::WouldBlock
                                    || e.kind() == std::io::ErrorKind::TimedOut =>
                            {
                                continue;
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                    // Consume trailing CRLF after chunk payload
                    let mut crlf = [0u8; 2];
                    let _ = reader.read_exact(&mut crlf);
                    let text = String::from_utf8_lossy(&buf[..got]);
                    if process_sse_text(&text, on_event) {
                        break;
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
        }
    } else {
        let mut buf = [0u8; 2048];
        loop {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&buf[..n]);
                    if process_sse_text(&text, on_event) {
                        break;
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    on_event(StreamEvent::Done {
        tok_per_sec: last_tps,
        completion_tokens: last_comp_toks,
    });
    Ok(())
}

fn parse_status_code(status_line: &str) -> Result<u16> {
    status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| anyhow!("Malformed HTTP status line: {}", status_line.trim()))
}

fn split_http_response(raw: &[u8]) -> Result<(u16, String, &[u8])> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow!("Incomplete HTTP response"))?;
    let head = String::from_utf8_lossy(&raw[..sep]).to_string();
    let first_line = head.lines().next().unwrap_or("");
    let status = parse_status_code(first_line)?;
    Ok((status, head, &raw[sep + 4..]))
}

fn is_chunked(headers: &str) -> bool {
    headers.lines().any(|l| {
        let low = l.to_ascii_lowercase();
        low.starts_with("transfer-encoding:") && low.contains("chunked")
    })
}

fn decode_chunked_body(body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < body.len() {
        let Some(rel_end) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = std::str::from_utf8(&body[pos..pos + rel_end])?.trim();
        let hex_str = line.split(';').next().unwrap_or("");
        let len = usize::from_str_radix(hex_str, 16)
            .with_context(|| format!("Invalid chunk length '{hex_str}'"))?;
        pos += rel_end + 2;
        if len == 0 {
            break;
        }
        if pos + len > body.len() {
            out.extend_from_slice(&body[pos..]);
            break;
        }
        out.extend_from_slice(&body[pos..pos + len]);
        pos += len + 2;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::split_thinking_blocks;

    #[test]
    fn chunked_decoder_and_connect_host_work() {
        assert_eq!(connect_host_port("0.0.0.0:8080"), "127.0.0.1:8080");
        assert_eq!(connect_host_port("http://127.0.0.1:8081/"), "127.0.0.1:8081");
        let chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(chunked).unwrap(), b"hello world");
    }

    #[test]
    fn split_thinking_extracts_closed_and_streaming_blocks() {
        let (t, a) = split_thinking_blocks("<think>step 1</think>\nFinal answer");
        assert_eq!(t.as_deref(), Some("step 1"));
        assert_eq!(a, "Final answer");

        let (t2, a2) = split_thinking_blocks("<think>still thinking...");
        assert_eq!(t2.as_deref(), Some("still thinking..."));
        assert_eq!(a2, "");
    }

    #[test]
    fn strip_ansi_cleans_hf_progress_output() {
        let raw = "\x1b[32mDownloading\x1b[0m Muse-Glimmer:  42%|████      | 4.2G/10.0G";
        assert_eq!(
            strip_ansi_escapes(raw),
            "Downloading Muse-Glimmer:  42%|████      | 4.2G/10.0G"
        );
    }
}
