//! Native Google Antigravity Code Assist provider.
//!
//! This is separate from google-antigravity (the ACP server). It speaks the
//! v1internal Code Assist protocol directly and reuses the Agy Open Astra token.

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
/// Compatibility for pre-release model entries from earlier win7 commits.
pub const LEGACY_API: &str = "antigravity-http";
pub const PROVIDER: &str = "google-antigravity-native";
pub const DEFAULT_ENDPOINT: &str = "https://daily-cloudcode-pa.googleapis.com/v1internal";

const CLIENT_METADATA: &str = r#"{"ideType":"ANTIGRAVITY","platform":"PLATFORM_UNSPECIFIED","pluginType":"GEMINI"}"#;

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

                // Match Agy Open Astra's Gemini safety defaults after the payload hook:
                // an extension cannot silently re-enable blocking or remove these thresholds.
                request["safetySettings"] = safety_settings();

                // Code Assist expects Antigravity's system instruction as a user-role Content.
                if let Some(system) = request.get_mut("systemInstruction").and_then(Value::as_object_mut) {
                    system.insert("role".into(), Value::String("user".into()));
                }

                let project = load_code_assist_project(&endpoint, &token, &model, &options).await?;
                let request_id = format!("agent-{}", random_uuid());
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

fn safety_settings() -> Value {
    json!([
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
    ])
}

fn antigravity_endpoint(model: &Model, options: &StreamOptions) -> String {
    let configured = ["CLOUD_CODE_URL", "AGY_CLOUD_CODE_URL", "CODE_ASSIST_ENDPOINT"]
        .iter()
        .find_map(|name| {
            options.env.get(*name).cloned().or_else(|| std::env::var(name).ok())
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
    if endpoint.ends_with("/v1internal") {
        endpoint.to_string()
    } else {
        format!("{endpoint}/v1internal")
    }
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
    let user_agent = format!(
        "antigravity/hub/2.17.0 (aidev_client; os_type={}; arch={}; cl=986210228)",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let defaults = vec![
        ("Content-Type", "application/json".to_string()),
        ("Accept", accept.to_string()),
        ("Authorization", format!("Bearer {token}")),
        ("User-Agent", user_agent),
        ("X-Goog-Api-Client", "google-cloud-sdk vscode_cloudshelleditor/0.1".to_string()),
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
    loaded["cloudaicompanionProject"]
        .as_str()
        .filter(|project| !project.trim().is_empty())
        .map(str::to_string)
        .or(explicit_project)
        .ok_or_else(|| {
            "Antigravity loadCodeAssist did not return cloudaicompanionProject; configure GOOGLE_CLOUD_PROJECT for an enterprise account.".into()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_settings_match_agy_open_astra_defaults() {
        let settings = safety_settings();
        let entries = settings.as_array().unwrap();
        assert_eq!(entries.len(), 4);
        assert!(entries.iter().all(|setting| setting["threshold"] == "BLOCK_NONE"));
        assert_eq!(entries[0]["category"], "HARM_CATEGORY_HARASSMENT");
        assert_eq!(entries[1]["category"], "HARM_CATEGORY_HATE_SPEECH");
        assert_eq!(entries[2]["category"], "HARM_CATEGORY_SEXUALLY_EXPLICIT");
        assert_eq!(entries[3]["category"], "HARM_CATEGORY_DANGEROUS_CONTENT");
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
        let model = Model {
            base_url: "https://daily-cloudcode-pa.googleapis.com/v1internal/".into(),
            ..Model::default()
        };
        assert_eq!(
            antigravity_endpoint(&model, &StreamOptions::default()),
            "https://daily-cloudcode-pa.googleapis.com/v1internal"
        );
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use crate::providers::mock_http::{MockHttp, Reply};
    use crate::providers::mock_server::{collect, frame};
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
        let server = MockHttp::start(vec![
            Reply::json(200, &json!({"cloudaicompanionProject": "consumer-project"})),
            Reply::sse(vec![frame(None, &wrapped)]),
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

        let load = server.request(0);
        assert_eq!(load.path, "/v1internal:loadCodeAssist");
        assert_eq!(load.headers["authorization"], "Bearer test-google-access-token");
        assert_eq!(load.json()["metadata"]["ideType"], "ANTIGRAVITY");

        let generation = server.request(1);
        assert_eq!(generation.path, "/v1internal:streamGenerateContent?alt=sse");
        assert_eq!(generation.headers["accept"], "text/event-stream");
        assert_eq!(generation.headers["client-metadata"], CLIENT_METADATA);
        let envelope = generation.json();
        assert_eq!(envelope["project"], "consumer-project");
        assert!(envelope["requestId"].as_str().unwrap().starts_with("agent-"));
        assert_eq!(envelope["model"], "gemini-3.8-flash");
        assert_eq!(envelope["requestType"], "agent");
        assert_eq!(envelope["request"]["systemInstruction"]["role"], "user");
        assert_eq!(envelope["request"]["safetySettings"], safety_settings());
    }
}
