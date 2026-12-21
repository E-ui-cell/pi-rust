//! Native Google Antigravity Code Assist provider.
//!
//! This is separate from google-antigravity (the ACP server). It speaks the
//! v1internal Code Assist protocol directly and reuses the Agy Open Astra token.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};

use serde_json::{Value, json};

use crate::auth::oauth::random_uuid;
use crate::providers::common::{HttpRequest, header_map};
use crate::providers::google;
use crate::providers::http_stream::{ResponseReport, SendConfig, send};
use crate::registry::{ApiProvider, StreamOptions};
use crate::request::apply_payload_hook;
use crate::stream::{AssistantMessageEventStream, error_stream};
use crate::types::{Context, Model, StopReason};

/// Model definitions use Pi's Google generative API family while this provider
/// dispatches them through the Antigravity Code Assist wire protocol.
pub const API: &str = "google-generative-ai";
/// Internal registry key for the Antigravity implementation. It must not replace
/// the generic Google Developer API provider registered under `API`.
pub const INTERNAL_API: &str = "antigravity-code-assist";
pub const PROVIDER: &str = "google-antigravity-native";
pub const DEFAULT_ENDPOINT: &str = "https://daily-cloudcode-pa.googleapis.com/v1internal";

pub(crate) const CLIENT_METADATA: &str =
    r#"{"ideType":"ANTIGRAVITY","platform":"PLATFORM_UNSPECIFIED","pluginType":"GEMINI"}"#;
pub(crate) const API_CLIENT: &str = "google-cloud-sdk vscode_cloudshelleditor/0.1";

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ProjectCacheKey {
    endpoint: String,
    token_hash: u64,
    project_hint: Option<String>,
}

static PROJECT_CACHE: LazyLock<Mutex<HashMap<ProjectCacheKey, String>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn project_cache_key(endpoint: &str, token: &str, project_hint: Option<&str>) -> ProjectCacheKey {
    let mut hasher = DefaultHasher::new();
    token.hash(&mut hasher);
    ProjectCacheKey {
        endpoint: endpoint.to_string(),
        token_hash: hasher.finish(),
        project_hint: project_hint.map(str::to_string),
    }
}

/// Project IDs are cached per endpoint, credential fingerprint and explicit project override.
/// The raw OAuth token is never retained as a cache key.
pub(crate) fn cached_code_assist_project(endpoint: &str, token: &str, project_hint: Option<&str>) -> Option<String> {
    let key = project_cache_key(endpoint, token, project_hint);
    PROJECT_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(&key).cloned()
}

pub(crate) fn remember_code_assist_project(endpoint: &str, token: &str, project_hint: Option<&str>, project: &str) {
    let key = project_cache_key(endpoint, token, project_hint);
    let mut cache = PROJECT_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if cache.len() >= 32 && !cache.contains_key(&key) {
        cache.clear();
    }
    cache.insert(key, project.to_string());
}

/// Match the Go/PowerShell Antigravity client identity values, not Rust target spellings.
pub(crate) fn antigravity_user_agent() -> String {
    let os = match std::env::consts::OS {
        "macos" => "darwin",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        "x86" => "386",
        other => other,
    };
    format!("antigravity/hub/2.17.0 (aidev_client; os_type={os}; arch={arch}; cl=986210228)")
}

#[cfg(test)]
fn antigravity_user_agent_for(os: &str, arch: &str) -> String {
    let os = if os == "macos" { "darwin" } else { os };
    let arch = match arch {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        "x86" => "386",
        other => other,
    };
    format!("antigravity/hub/2.17.0 (aidev_client; os_type={os}; arch={arch}; cl=986210228)")
}

pub struct AntigravityNative;

impl ApiProvider for AntigravityNative {
    fn stream(&self, model: &Model, context: &Context, options: StreamOptions) -> AssistantMessageEventStream {
        let Some(token) = options.api_key.clone().filter(|value| !value.trim().is_empty()) else {
            return error_stream(
                model,
                StopReason::Error,
                "Google Antigravity native needs the Agy Open Astra token at ~/.gemini/antigravity-cli/antigravity-oauth-token.",
            );
        };

        let params = match google::build_params(model, context, &options, false) {
            Ok(params) => params,
            Err(error) => return error_stream(model, StopReason::Error, error),
        };

        let endpoint = antigravity_endpoint(model, &options);
        let prepare = {
            let model = model.clone();
            let options = options.clone();
            async move {
                let params = apply_payload_hook(params, options.on_payload.as_ref(), &model).await;
                let (model_id, mut request) = google::to_wire(&params)?;

                // Gemma removes Gemini Developer API safetySettings for Antigravity requests.
                // Do not send the public Gemini API's safetySettings field to Code Assist.
                if let Some(object) = request.as_object_mut() {
                    object.remove("safetySettings");
                }

                // Code Assist expects Antigravity's system instruction as a user-role Content.
                if let Some(system) = request.get_mut("systemInstruction").and_then(Value::as_object_mut) {
                    system.insert("role".into(), Value::String("user".into()));
                }

                let project = load_code_assist_project(&endpoint, &token, &model, &options).await?;
                // Gemma uses Guid.ToString("N"): 32 hexadecimal characters without hyphens.
                let request_id = format!("agent-{}", random_uuid().replace('-', ""));
                let envelope = json!({
                    "project": project,
                    "requestId": request_id,
                    "request": request,
                    "model": model_id,
                    "userAgent": "antigravity",
                    "requestType": "agent"
                });
                let url = format!("{endpoint}:streamGenerateContent?alt=sse");
                Ok(HttpRequest {
                    url,
                    headers: antigravity_headers(&token, "text/event-stream", &model, &options),
                    body: envelope,
                })
            }
        };

        google::spawn_antigravity_stream(model, options, "Antigravity", prepare)
    }
}

fn antigravity_endpoint(model: &Model, options: &StreamOptions) -> String {
    let configured = ["CLOUD_CODE_URL", "AGY_CLOUD_CODE_URL", "CODE_ASSIST_ENDPOINT"]
        .iter()
        .find_map(|name| {
            options
                .env
                .get(*name)
                .cloned()
                .or_else(|| std::env::var(name).ok())
                .filter(|value| !value.trim().is_empty())
        })
        .or_else(|| {
            let value = model.base_url.trim();
            (!value.is_empty() && (value.starts_with("https://") || value.starts_with("http://")))
                .then(|| value.to_string())
        })
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());

    normalize_antigravity_endpoint(&configured)
}

/// Antigravity's Code Assist methods are RPC-style paths beneath `/v1internal`.
/// Model definitions may supply either the host root or the complete v1internal base.
fn normalize_antigravity_endpoint(value: &str) -> String {
    let endpoint = value.trim().trim_end_matches('/');
    if endpoint.ends_with("/v1internal") { endpoint.to_string() } else { format!("{endpoint}/v1internal") }
}

fn project_hint(options: &StreamOptions) -> Option<String> {
    ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT_ID"].iter().find_map(|name| {
        options.env.get(*name).cloned().or_else(|| std::env::var(name).ok()).filter(|value| !value.trim().is_empty())
    })
}

fn antigravity_headers(
    token: &str,
    accept: &str,
    model: &Model,
    options: &StreamOptions,
) -> reqwest::header::HeaderMap {
    let defaults = vec![
        ("Content-Type", "application/json; charset=utf-8".to_string()),
        ("Accept", accept.to_string()),
        ("Authorization", format!("Bearer {token}")),
        ("User-Agent", antigravity_user_agent()),
        ("X-Goog-Api-Client", API_CLIENT.to_string()),
        ("Client-Metadata", CLIENT_METADATA.to_string()),
    ];
    header_map(defaults, model, options)
}

async fn load_code_assist_project(
    endpoint: &str,
    token: &str,
    model: &Model,
    options: &StreamOptions,
) -> Result<String, String> {
    let explicit_project = project_hint(options);
    if let Some(project) = cached_code_assist_project(endpoint, token, explicit_project.as_deref()) {
        return Ok(project);
    }
    let mut metadata = json!({
        "ideType": "ANTIGRAVITY",
        "platform": "PLATFORM_UNSPECIFIED",
        "pluginType": "GEMINI"
    });
    let mut body = json!({"metadata": metadata});
    if let Some(project) = explicit_project.as_deref() {
        body["cloudaicompanionProject"] = json!(project);
        metadata["duetProject"] = json!(project);
        body["metadata"] = metadata;
    }

    let request = HttpRequest {
        url: format!("{endpoint}:loadCodeAssist"),
        headers: antigravity_headers(token, "application/json", model, options),
        body,
    };
    let config =
        SendConfig { max_retries: options.max_retries.unwrap_or(0), timeout: None, report: ResponseReport::Never };
    let response = send(&request, model, options, &config)
        .await
        .map_err(|error| format!("Antigravity loadCodeAssist request failed: {error}"))?;
    let status = response.status();
    let raw = response.text().await.map_err(|error| format!("Read Antigravity loadCodeAssist response: {error}"))?;
    if !status.is_success() {
        return Err(format!("Antigravity loadCodeAssist returned {status}: {raw}"));
    }
    let loaded: Value =
        serde_json::from_str(&raw).map_err(|error| format!("Decode Antigravity loadCodeAssist response: {error}"))?;
    let project = loaded["cloudaicompanionProject"]
        .as_str()
        .filter(|project| !project.trim().is_empty())
        .map(str::to_string)
        .or(explicit_project.clone())
        .ok_or_else(|| {
            "Antigravity loadCodeAssist did not return cloudaicompanionProject; configure GOOGLE_CLOUD_PROJECT for an enterprise account.".to_string()
        })?;
    remember_code_assist_project(endpoint, token, explicit_project.as_deref(), &project);
    Ok(project)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_agent_matches_gemma_and_go_arch_names() {
        assert_eq!(
            antigravity_user_agent_for("windows", "x86_64"),
            "antigravity/hub/2.17.0 (aidev_client; os_type=windows; arch=amd64; cl=986210228)"
        );
        assert_eq!(
            antigravity_user_agent_for("macos", "aarch64"),
            "antigravity/hub/2.17.0 (aidev_client; os_type=darwin; arch=arm64; cl=986210228)"
        );
    }

    #[test]
    fn project_cache_is_scoped_to_endpoint_credential_and_project_override() {
        let suffix = random_uuid();
        let endpoint = format!("https://cache-{suffix}.example/v1internal");
        remember_code_assist_project(&endpoint, "token-a", None, "project-a");
        assert_eq!(cached_code_assist_project(&endpoint, "token-a", None).as_deref(), Some("project-a"));
        assert_eq!(cached_code_assist_project(&endpoint, "token-b", None), None);
        assert_eq!(cached_code_assist_project(&endpoint, "token-a", Some("other-project")), None);
    }

    #[test]
    fn endpoint_env_overrides_model_base_url() {
        let model = Model { base_url: "https://model.example".into(), ..Model::default() };
        let options = StreamOptions {
            env: [("AGY_CLOUD_CODE_URL".to_string(), "https://env.example/".to_string())].into(),
            ..StreamOptions::default()
        };
        assert_eq!(antigravity_endpoint(&model, &options), "https://env.example/v1internal");
    }

    #[test]
    fn model_base_url_is_used_when_no_endpoint_override_exists() {
        let model = Model { base_url: "https://custom.example/".into(), ..Model::default() };
        assert_eq!(antigravity_endpoint(&model, &StreamOptions::default()), "https://custom.example/v1internal");
    }

    #[test]
    fn an_existing_v1internal_base_is_not_duplicated() {
        let model =
            Model { base_url: "https://daily-cloudcode-pa.googleapis.com/v1internal/".into(), ..Model::default() };
        assert_eq!(
            antigravity_endpoint(&model, &StreamOptions::default()),
            "https://daily-cloudcode-pa.googleapis.com/v1internal"
        );
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use crate::providers::mock_server::{MockResponse, MockServer, collect, frame};
    use crate::types::{Message, StopReason};

    #[tokio::test]
    async fn streams_wrapped_antigravity_response_using_shared_google_normalizer() {
        let wrapped = json!({
            "traceId": "antigravity-trace-1",
            "response": {
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "Antigravity works"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 4,
                    "totalTokenCount": 14
                }
            }
        });
        let server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::Sse(vec![frame(None, &wrapped)]),
        ])
        .await;
        let model = Model {
            id: "gemini-3.8-flash".into(),
            name: "Gemini 3.8 Flash".into(),
            api: API.into(),
            provider: PROVIDER.into(),
            base_url: server.base_url.clone(),
            reasoning: true,
            input: vec!["text".into(), "image".into()],
            context_window: 1_048_576,
            max_tokens: 65_536,
            ..Model::default()
        };
        let context = Context {
            system_prompt: Some("Be precise".into()),
            messages: vec![Message::user("hello")],
            ..Context::default()
        };
        let options = StreamOptions {
            api_key: Some("test-google-access-token".into()),
            on_payload: Some(crate::registry::payload_hook(|payload, _| {
                let mut payload = payload.clone();
                payload["config"]["safetySettings"] = json!([
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_HIGH_AND_ABOVE"}
                ]);
                Some(payload)
            })),
            ..StreamOptions::default()
        };

        let (events, message) = collect(AntigravityNative.stream(&model, &context, options)).await;
        assert_eq!(message.stop_reason, StopReason::Stop);
        assert_eq!(message.text(), "Antigravity works");
        assert_eq!(message.response_id.as_deref(), Some("antigravity-trace-1"));
        assert_eq!(message.api, API);
        assert_eq!(message.provider, PROVIDER);
        assert!(events.iter().any(|event| matches!(event, crate::stream::AssistantMessageEvent::TextDelta { .. })));

        let load = server.request().await;
        assert_eq!(load.path, "/v1internal:loadCodeAssist");
        assert_eq!(load.headers["authorization"], "Bearer test-google-access-token");
        assert_eq!(load.json()["metadata"]["ideType"], "ANTIGRAVITY");

        let generation = server.request().await;
        assert_eq!(generation.path, "/v1internal:streamGenerateContent?alt=sse");
        assert_eq!(generation.headers["accept"], "text/event-stream");
        assert!(
            generation.headers["user-agent"].contains("arch=amd64")
                || generation.headers["user-agent"].contains("arch=arm64")
        );
        assert_eq!(generation.headers["client-metadata"], CLIENT_METADATA);
        let envelope = generation.json();
        assert_eq!(envelope["project"], "consumer-project");
        let request_id = envelope["requestId"].as_str().unwrap();
        assert!(request_id.starts_with("agent-"));
        assert_eq!(request_id.len(), 38);
        assert!(!request_id[6..].contains('-'));
        assert_eq!(envelope["model"], "gemini-3.8-flash");
        assert_eq!(envelope["requestType"], "agent");
        assert_eq!(envelope["request"]["systemInstruction"]["role"], "user");
        assert!(envelope["request"].get("safetySettings").is_none());
    }
}
