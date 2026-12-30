//! Native Google Antigravity Code Assist provider.
//!
//! This is separate from google-antigravity (the ACP server). It speaks the
//! v1internal Code Assist protocol directly and reuses the Agy Open Astra token.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::auth::oauth::{current_external_access_token, external_auth_method, random_uuid};
use crate::providers::common::{HttpRequest, header_map};
use crate::providers::google;
use crate::providers::http_stream::{ResponseReport, SendConfig, send};
use crate::registry::{ApiProvider, StreamOptions};
use crate::request::{SendOptions, apply_payload_hook, post_json};
use crate::retry::{ProviderRequestError, cancellable_sleep};
use crate::stream::{AssistantMessageEventStream, error_stream};
use crate::types::{Context, Model, StopReason};
use tokio_util::sync::CancellationToken;

/// Model definitions use Pi's Google generative API family while this provider
/// dispatches them through the Antigravity Code Assist wire protocol.
pub const API: &str = "google-generative-ai";
/// Internal registry key for the Antigravity implementation. It must not replace
/// the generic Google Developer API provider registered under `API`.
pub const INTERNAL_API: &str = "antigravity-code-assist";
pub const PROVIDER: &str = "google-antigravity-native";
pub const DEFAULT_ENDPOINT: &str = "https://daily-cloudcode-pa.googleapis.com/v1internal";
pub const DEFAULT_SEARCH_MODEL: &str = "gemini-3.1-flash-lite";
const MAX_SEARCH_OUTPUT_CHARS: usize = 64_000;

const SEARCH_SYSTEM_PROMPT: &str = "You are a web research tool. Use Google Search to investigate the supplied query. Return a concise factual research brief, preserve uncertainty and dates, and include source-specific details. Do not invent sources or claim to have searched unless grounding metadata is returned.";
const SEARCH_USER_PREFIX: &str = "Search the web for this exact request. Return a concise factual research brief grounded in the search results. Request: ";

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
static SEARCH_MODEL_CACHE: LazyLock<Mutex<HashMap<ProjectCacheKey, Option<Vec<String>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundedSearchSource {
    pub title: String,
    pub uri: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundedSearchResult {
    pub query: String,
    pub research: String,
    pub sources: Vec<GroundedSearchSource>,
    pub search_queries: Vec<String>,
    pub search_model: String,
}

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

/// An absent value means the account did not advertise this field. An empty list means it
/// explicitly advertised no search models. The outer option indicates whether it was probed.
pub(crate) fn cached_search_model_ids(
    endpoint: &str,
    token: &str,
    project_hint: Option<&str>,
) -> Option<Option<Vec<String>>> {
    let key = project_cache_key(endpoint, token, project_hint);
    SEARCH_MODEL_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(&key).cloned()
}

pub(crate) fn remember_search_model_ids(
    endpoint: &str,
    token: &str,
    project_hint: Option<&str>,
    ids: Option<Vec<String>>,
) {
    let key = project_cache_key(endpoint, token, project_hint);
    let mut cache = SEARCH_MODEL_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if cache.len() >= 32 && !cache.contains_key(&key) {
        cache.clear();
    }
    cache.insert(key, ids);
}

/// Parse the account capability field while preserving absent, null, and explicitly empty values.
pub(crate) fn web_search_model_ids(catalog: &Value) -> Option<Vec<String>> {
    let field = catalog.get("webSearchModelIds").or_else(|| {
        ["response", "data", "result"]
            .iter()
            .find_map(|key| catalog.get(*key).and_then(|value| value.get("webSearchModelIds")))
    })?;
    if field.is_null() {
        return None;
    }
    let values: Vec<&Value> = match field {
        Value::Array(values) => values.iter().collect(),
        Value::String(_) => vec![field],
        _ => Vec::new(),
    };
    Some(values.into_iter().filter_map(Value::as_str).filter_map(normalize_search_model_id).collect())
}

fn normalize_search_model_id(value: &str) -> Option<String> {
    let value = value.trim().strip_prefix("models/").unwrap_or(value.trim()).trim();
    (!value.is_empty() && !value.chars().any(char::is_whitespace)).then(|| value.to_string())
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

/// Build a Gemini-compatible context without importing Gemini Developer API's default
/// strict-sampling preference into Antigravity Code Assist requests.
///
/// Built-in Pi tools advertise JSON-schema sampling as "prefer". The generic Google provider
/// interprets that as VALIDATED for Gemini 3 and rewrites schemas for strict mode. Pi-Go's
/// Antigravity adapter sends those declarations without that automatic promotion. Keep an
/// explicit "require" request intact; drop only preferences that Antigravity should treat as
/// ordinary function declarations.
fn antigravity_request_context(context: &Context) -> Context {
    let mut context = context.clone();
    for tool in &mut context.tools {
        let requires_strict = tool
            .constrained_sampling
            .as_ref()
            .and_then(|config| config.get("strict"))
            .and_then(Value::as_str)
            == Some("require");
        if !requires_strict {
            tool.constrained_sampling = None;
        }
    }
    context
}

pub struct AntigravityNative;

impl ApiProvider for AntigravityNative {
    fn stream(&self, model: &Model, context: &Context, options: StreamOptions) -> AssistantMessageEventStream {
        // The generic Gemini adapter promotes built-in tools' "strict: prefer" setting
        // to functionCallingConfig.mode=VALIDATED for Gemini 3. The Antigravity Code Assist
        // adapter in pi-go sends ordinary function declarations and leaves that mode unset.
        // Preserve explicitly required strict tools, but do not impose strict validation just
        // because a tool prefers it.
        let request_context = antigravity_request_context(context);
        let mut params = match google::build_params(model, &request_context, &options, false) {
            Ok(params) => params,
            Err(error) => return error_stream(model, StopReason::Error, error),
        };
        remove_implicit_max_output_tokens(&mut params, options.max_tokens.is_some());

        let endpoint = antigravity_endpoint(model, &options);
        let prepare = {
            let model = model.clone();
            let options = options.clone();
            async move {
                // Agy/Gemma share and refresh this file. Prefer its current token over a cached
                // Pi auth.json copy so both clients send the same credential.
                let token = current_external_access_token(options.cancel.clone())
                    .await
                    .map_err(|error| error.to_string())?
                    .or_else(|| options.api_key.clone().filter(|value| !value.trim().is_empty()))
                    .ok_or_else(|| {
                        "Google Antigravity native needs the Agy token at ~/.gemini/antigravity-cli/antigravity-oauth-token."
                            .to_string()
                    })?;
                let params = apply_payload_hook(params, options.on_payload.as_ref(), &model).await;
                let (model_id, mut request) = google::to_wire(&params)?;
                normalize_antigravity_tool_schemas(&mut request);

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
                let url = format!("{endpoint}:generateContent");
                Ok(HttpRequest {
                    url,
                    headers: antigravity_headers(
                        &token,
                        "application/json",
                        "application/json",
                        &model,
                        &options,
                    ),
                    body: envelope,
                })
            }
        };

        google::spawn_antigravity_response(model, options, "Antigravity", prepare)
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

/// Agy does not send GOOGLE_CLOUD_PROJECT for consumer OAuth accounts.
pub(crate) fn project_hint_for_auth_method(
    auth_method: Option<&str>,
    project: Option<String>,
) -> Option<String> {
    if auth_method.is_none_or(|method| method.trim().eq_ignore_ascii_case("consumer")) {
        None
    } else {
        project
    }
}

fn effective_project_hint(options: &StreamOptions) -> Option<String> {
    project_hint_for_auth_method(external_auth_method().as_deref(), project_hint(options))
}

/// Catalogue maxTokens is a capability ceiling, not a request default. Gemma leaves
/// MIRA_MAX_OUTPUT_TOKENS unset by default. Explicit pi max_tokens is preserved.
fn remove_implicit_max_output_tokens(params: &mut Value, explicit: bool) {
    if explicit {
        return;
    }
    if let Some(config) = params.get_mut("config").and_then(Value::as_object_mut) {
        config.remove("maxOutputTokens");
    }
}

/// Antigravity Code Assist uses FunctionDeclaration.parameters (Schema).
/// The shared public Gemini converter emits parametersJsonSchema, so translate
/// that field and normalize the schema to the subset accepted by Code Assist.
fn normalize_antigravity_tool_schemas(request: &mut Value) {
    let Some(groups) = request.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    for group in groups {
        let Some(declarations) = group.get_mut("functionDeclarations").and_then(Value::as_array_mut) else {
            continue;
        };
        for declaration in declarations {
            let Some(declaration) = declaration.as_object_mut() else {
                continue;
            };
            if let Some(schema) = declaration.remove("parametersJsonSchema")
                && !declaration.contains_key("parameters")
            {
                declaration.insert("parameters".into(), schema);
            }
            if let Some(schema) = declaration.get_mut("parameters") {
                let sanitized = google::convert::sanitize_for_open_api(schema);
                *schema = clean_antigravity_schema(&sanitized);
            }
        }
    }
}

fn clean_antigravity_schema(value: &Value) -> Value {
    let Some(schema) = value.as_object() else {
        return value.clone();
    };

    let mut cleaned = Map::new();
    let mut union_types = Vec::new();
    let mut has_type_union = false;
    let mut allows_null = false;

    for (key, value) in schema {
        if key.to_ascii_lowercase().starts_with("x-") {
            continue;
        }
        match key.as_str() {
            "type" if value.is_array() => {
                has_type_union = true;
                for value in value.as_array().into_iter().flatten() {
                    let Some(type_name) = value.as_str().filter(|name| !name.is_empty()) else {
                        continue;
                    };
                    if type_name.eq_ignore_ascii_case("null") {
                        allows_null = true;
                    } else {
                        union_types.push(type_name.to_string());
                    }
                }
            }
            "properties" | "$defs" | "definitions" | "patternProperties" | "dependentSchemas" => {
                cleaned.insert(key.clone(), clean_antigravity_schema_map(value));
            }
            "items"
            | "additionalProperties"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contains"
            | "propertyNames"
            | "unevaluatedProperties"
            | "unevaluatedItems"
            | "contentSchema"
            | "dependencies" => {
                cleaned.insert(key.clone(), clean_antigravity_schema_value(value));
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                cleaned.insert(key.clone(), clean_antigravity_schema_array(value));
            }
            _ => {
                cleaned.insert(key.clone(), value.clone());
            }
        }
    }

    if has_type_union {
        union_types.sort();
        union_types.dedup();
        match union_types.len() {
            0 => {}
            1 => {
                cleaned.insert("type".into(), json!(union_types[0]));
            }
            _ if !cleaned.contains_key("anyOf") => {
                cleaned.insert(
                    "anyOf".into(),
                    Value::Array(union_types.iter().map(|type_name| json!({"type": type_name})).collect()),
                );
            }
            _ => {}
        }
        if allows_null {
            cleaned.insert("nullable".into(), json!(true));
        }
    }

    Value::Object(cleaned)
}

fn clean_antigravity_schema_map(value: &Value) -> Value {
    let Some(mapping) = value.as_object() else {
        return value.clone();
    };
    Value::Object(
        mapping
            .iter()
            .map(|(name, schema)| {
                let schema = if schema.is_object() {
                    clean_antigravity_schema(schema)
                } else {
                    schema.clone()
                };
                (name.clone(), schema)
            })
            .collect(),
    )
}

fn clean_antigravity_schema_array(value: &Value) -> Value {
    let Some(items) = value.as_array() else {
        return clean_antigravity_schema_value(value);
    };
    Value::Array(
        items
            .iter()
            .map(|schema| {
                if schema.is_object() {
                    clean_antigravity_schema(schema)
                } else {
                    schema.clone()
                }
            })
            .collect(),
    )
}

fn clean_antigravity_schema_value(value: &Value) -> Value {
    if value.is_object() {
        clean_antigravity_schema(value)
    } else if value.is_array() {
        clean_antigravity_schema_array(value)
    } else {
        value.clone()
    }
}

fn antigravity_headers(
    token: &str,
    content_type: &str,
    accept: &str,
    model: &Model,
    options: &StreamOptions,
) -> reqwest::header::HeaderMap {
    let defaults = vec![
        ("Content-Type", content_type.to_string()),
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
    let explicit_project = effective_project_hint(options);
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
        headers: antigravity_headers(token, "application/json", "application/json", model, options),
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

async fn code_assist_post_json(
    endpoint: &str,
    method: &str,
    token: &str,
    model: &Model,
    options: &StreamOptions,
    body: Value,
) -> Result<Value, ProviderRequestError> {
    let request = HttpRequest {
        url: format!("{endpoint}:{method}"),
        headers: antigravity_headers(token, "application/json", "application/json", model, options),
        body,
    };
    let send_options = SendOptions {
        env: &options.env,
        cancel: &options.cancel,
        timeout_ms: options.timeout_ms,
        max_retries: 0,
        max_retry_delay_ms: options.max_retry_delay_ms,
        no_retry_statuses: &[],
        label: None,
    };
    post_json(&request, &send_options).await.map(|(_, response)| response)
}

fn search_error_text(error: &ProviderRequestError) -> String {
    match (error.status, error.body.as_deref().filter(|body| !body.trim().is_empty())) {
        (Some(status), Some(body)) => format!("HTTP {status}: {}", body.trim()),
        (Some(status), None) => format!("HTTP {status}: {}", error.message),
        (None, _) => error.message.clone(),
    }
}

fn transient_search_error(error: &ProviderRequestError) -> bool {
    if error.aborted {
        return false;
    }
    let text = format!("{} {}", error.message, error.body.as_deref().unwrap_or_default()).to_ascii_lowercase();
    if text.contains("resource_exhausted") || text.contains("quota_exhausted") {
        return false;
    }
    if matches!(error.status, Some(429 | 500 | 502 | 503 | 504)) {
        return true;
    }
    [
        "model_capacity_exhausted",
        "temporarily unavailable",
        "connection reset",
        "connection closed",
        "timed out",
        "timeout",
    ]
    .iter()
    .any(|marker| text.contains(marker))
}

struct SearchAttemptFailure {
    message: String,
    transient: bool,
}

fn json_search_failure(value: &Value) -> Option<SearchAttemptFailure> {
    let error = value.get("error").or_else(|| value.pointer("/response/error"))?;
    if !error.is_object() {
        return None;
    }
    let code = error["code"].as_u64().or_else(|| error["code"].as_str().and_then(|value| value.parse::<u64>().ok()));
    let status = error["status"].as_str().unwrap_or_default();
    let message = error["message"].as_str().unwrap_or("Google Search request failed");
    let status_upper = status.to_ascii_uppercase();
    let message_upper = message.to_ascii_uppercase();
    let quota_exhausted = ["RESOURCE_EXHAUSTED", "QUOTA_EXHAUSTED"]
        .iter()
        .any(|marker| status_upper.contains(marker) || message_upper.contains(marker));
    let transient = !quota_exhausted
        && (matches!(code, Some(429 | 500 | 502 | 503 | 504))
            || ["MODEL_CAPACITY_EXHAUSTED", "UNAVAILABLE"]
                .iter()
                .any(|marker| status_upper.contains(marker) || message_upper.contains(marker)));
    Some(SearchAttemptFailure {
        message: format!("Antigravity Code Assist search returned an error: {error}"),
        transient,
    })
}

async fn search_model_candidates(
    preferred: &str,
    endpoint: &str,
    token: &str,
    project: &str,
    model: &Model,
    options: &StreamOptions,
) -> Result<Vec<String>, String> {
    let project_override = effective_project_hint(options);
    let advertised = match cached_search_model_ids(endpoint, token, project_override.as_deref()) {
        Some(ids) => ids,
        None => {
            let fetched = code_assist_post_json(
                endpoint,
                "fetchAvailableModels",
                token,
                model,
                options,
                json!({"project": project}),
            )
            .await;
            let ids = match fetched {
                Ok(catalog) => web_search_model_ids(&catalog),
                Err(error) if error.aborted || options.cancel.is_cancelled() => {
                    return Err("Google Search was cancelled while reading account capabilities.".into());
                }
                Err(_) => None,
            };
            remember_search_model_ids(endpoint, token, project_override.as_deref(), ids.clone());
            ids
        }
    };

    let mut candidates = Vec::new();
    match advertised {
        Some(ids) => {
            if ids.iter().any(|id| id == preferred) {
                candidates.push(preferred.to_string());
            }
            for id in ids {
                if !candidates.contains(&id) {
                    candidates.push(id);
                }
            }
        }
        None if !preferred.is_empty() => candidates.push(preferred.to_string()),
        None => {}
    }
    if candidates.is_empty() {
        return Err("Google did not advertise any Search-capable Antigravity models for this account.".into());
    }
    Ok(candidates)
}

fn search_request_payload(query: &str) -> Value {
    json!({
        "systemInstruction": {
            "role": "user",
            "parts": [{"text": SEARCH_SYSTEM_PROMPT}]
        },
        "contents": [{
            "role": "user",
            "parts": [{"text": format!("{SEARCH_USER_PREFIX}{query}")}]
        }],
        "tools": [{"googleSearch": {}}],
        "toolConfig": {"includeServerSideToolInvocations": true}
    })
}

fn parse_grounded_search_response(
    payload: &Value,
    query: &str,
    search_model: &str,
) -> Result<GroundedSearchResult, SearchAttemptFailure> {
    if let Some(failure) = json_search_failure(payload) {
        return Err(failure);
    }
    let response = payload.get("response").filter(|response| response.is_object()).unwrap_or(payload);
    if let Some(failure) = json_search_failure(response) {
        return Err(failure);
    }
    let Some(candidate) = response["candidates"].as_array().and_then(|candidates| candidates.first()) else {
        return Err(SearchAttemptFailure {
            message: format!("Google Search returned no candidates from model '{search_model}'."),
            transient: false,
        });
    };
    let Some(metadata) = candidate.get("groundingMetadata").filter(|metadata| metadata.is_object()) else {
        return Err(SearchAttemptFailure {
            message: format!(
                "Model '{search_model}' returned no Google Search grounding metadata. No ungrounded text will be presented as search results."
            ),
            transient: false,
        });
    };

    let search_queries: Vec<String> = metadata
        .get("webSearchQueries")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect();

    let mut sources = Vec::new();
    let mut seen_uris = HashSet::new();
    for chunk in metadata.get("groundingChunks").and_then(Value::as_array).into_iter().flatten() {
        let Some(web) = chunk.get("web").filter(|web| web.is_object()) else { continue };
        let Some(uri) = web.get("uri").and_then(Value::as_str).map(str::trim).filter(|uri| !uri.is_empty()) else {
            continue;
        };
        if seen_uris.insert(uri.to_string()) {
            let title = web.get("title").and_then(Value::as_str).map(str::trim).filter(|title| !title.is_empty());
            sources.push(GroundedSearchSource { title: title.unwrap_or(uri).to_string(), uri: uri.to_string() });
        }
    }

    if search_queries.is_empty() && sources.is_empty() {
        return Err(SearchAttemptFailure {
            message: format!(
                "Model '{search_model}' returned empty Google Search grounding metadata. No ungrounded text will be presented as search results."
            ),
            transient: false,
        });
    }

    let text_parts: Vec<String> = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|part| part.get("thought") != Some(&Value::Bool(true)))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .collect();

    let mut sections = Vec::new();
    if !text_parts.is_empty() {
        sections.push(text_parts.join("\n\n"));
    }
    if !search_queries.is_empty() {
        sections.push(format!(
            "Google Search queries:\n{}",
            search_queries.iter().map(|value| format!("- {value}")).collect::<Vec<_>>().join("\n")
        ));
    }
    if !sources.is_empty() {
        sections.push(format!(
            "Google Search sources:\n{}",
            sources.iter().map(|source| format!("- {} — {}", source.title, source.uri)).collect::<Vec<_>>().join("\n")
        ));
    }
    let mut research = sections.join("\n\n");
    if research.trim().is_empty() {
        return Err(SearchAttemptFailure {
            message: format!("Model '{search_model}' returned grounding metadata but no readable research or sources."),
            transient: false,
        });
    }
    if research.chars().count() > MAX_SEARCH_OUTPUT_CHARS {
        research = research.chars().take(MAX_SEARCH_OUTPUT_CHARS).collect();
        research.push_str("\n[Search results truncated]");
    }
    Ok(GroundedSearchResult {
        query: query.to_string(),
        research,
        sources,
        search_queries,
        search_model: search_model.to_string(),
    })
}

/// Search with Antigravity's native Google Search grounding backend and require real grounding metadata.
///
/// For an Antigravity chat turn, its selected model is the preferred search model. For other
/// providers, MIRA_SEARCH_MODEL (or the Gemma-compatible default) is preferred. When the account
/// advertises webSearchModelIds, that list controls which models are tried.
pub async fn google_search(
    selected_model: &Model,
    token: &str,
    query: &str,
    cancel: CancellationToken,
) -> Result<GroundedSearchResult, String> {
    let token = current_external_access_token(cancel.clone())
        .await
        .map_err(|error| error.to_string())?
        .unwrap_or_else(|| token.to_string());
    google_search_with_env(selected_model, &token, query, cancel, Default::default()).await
}

async fn google_search_with_env(
    selected_model: &Model,
    token: &str,
    query: &str,
    cancel: CancellationToken,
    env: std::collections::BTreeMap<String, String>,
) -> Result<GroundedSearchResult, String> {
    if query.trim().is_empty() {
        return Err("web_search requires a non-empty query.".into());
    }
    if token.trim().is_empty() {
        return Err("Google Search requires Antigravity OAuth.".into());
    }

    let preferred = if selected_model.provider == PROVIDER {
        selected_model.id.clone()
    } else {
        env.get("MIRA_SEARCH_MODEL")
            .cloned()
            .or_else(|| std::env::var("MIRA_SEARCH_MODEL").ok())
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_SEARCH_MODEL.to_string())
    };

    let options = StreamOptions {
        api_key: Some(token.to_string()),
        cancel,
        max_retries: Some(0),
        max_retry_delay_ms: Some(12_000),
        env,
        ..StreamOptions::default()
    };
    let endpoint_model = if selected_model.provider == PROVIDER {
        selected_model.clone()
    } else {
        Model {
            id: preferred.clone(),
            name: preferred.clone(),
            api: API.to_string(),
            provider: PROVIDER.to_string(),
            base_url: DEFAULT_ENDPOINT.to_string(),
            ..Model::default()
        }
    };
    let endpoint = antigravity_endpoint(&endpoint_model, &options);
    let project = load_code_assist_project(&endpoint, token, &endpoint_model, &options).await?;
    let candidates = search_model_candidates(&preferred, &endpoint, token, &project, &endpoint_model, &options).await?;

    let payload = search_request_payload(query);
    let mut last_error = "No Antigravity search model returned a grounded response.".to_string();
    for candidate in candidates {
        let model = if selected_model.provider == PROVIDER {
            let mut model = selected_model.clone();
            model.id = candidate.clone();
            model
        } else {
            Model {
                id: candidate.clone(),
                name: candidate.clone(),
                api: API.to_string(),
                provider: PROVIDER.to_string(),
                base_url: endpoint.clone(),
                ..Model::default()
            }
        };
        let envelope = json!({
            "project": project,
            "requestId": format!("agent-{}", random_uuid().replace('-', "")),
            "request": payload,
            "model": candidate,
            "userAgent": "antigravity",
            "requestType": "agent"
        });
        let request = HttpRequest {
            url: format!("{endpoint}:generateContent"),
            headers: antigravity_headers(token, "application/json", "application/json", &model, &options),
            body: envelope,
        };

        for attempt in 0..3 {
            let send_options = SendOptions {
                env: &options.env,
                cancel: &options.cancel,
                timeout_ms: options.timeout_ms,
                max_retries: 0,
                max_retry_delay_ms: options.max_retry_delay_ms,
                no_retry_statuses: &[],
                label: None,
            };
            match post_json(&request, &send_options).await {
                Ok((_, response)) => match parse_grounded_search_response(&response, query, &candidate) {
                    Ok(result) => return Ok(result),
                    Err(failure) => {
                        last_error = failure.message;
                        if !failure.transient || attempt == 2 {
                            break;
                        }
                    }
                },
                Err(error) => {
                    if error.aborted || options.cancel.is_cancelled() {
                        return Err("Google Search was cancelled.".into());
                    }
                    let transient = transient_search_error(&error);
                    last_error = format_search_request_failure(&candidate, &error);
                    if !transient || attempt == 2 {
                        break;
                    }
                }
            }

            let delay = Duration::from_secs((2u64 << attempt).min(12));
            if !cancellable_sleep(delay, Some(&options.cancel)).await {
                return Err("Google Search was cancelled.".into());
            }
        }
    }

    Err(format!(
        "Google Search failed on all configured or account-advertised candidate models. Last error: {last_error}"
    ))
}

fn format_search_request_failure(model: &str, error: &ProviderRequestError) -> String {
    format!("Google Search with model '{model}' failed: {}", search_error_text(error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antigravity_uses_code_assist_function_parameter_schema() {
        let mut request = json!({
            "tools": [{
                "functionDeclarations": [{
                    "name": "lookup",
                    "parametersJsonSchema": {
                        "type": "object",
                        "x-mcp-header": true,
                        "properties": {
                            "query": {
                                "type": ["string", "null"],
                                "x-internal": "remove"
                            }
                        },
                        "required": ["query"]
                    }
                }]
            }]
        });

        normalize_antigravity_tool_schemas(&mut request);

        let declaration = &request["tools"][0]["functionDeclarations"][0];
        assert!(declaration.get("parametersJsonSchema").is_none());
        assert_eq!(declaration["parameters"]["type"], "object");
        assert_eq!(declaration["parameters"]["properties"]["query"]["type"], "string");
        assert_eq!(declaration["parameters"]["properties"]["query"]["nullable"], true);
        assert!(declaration["parameters"].get("x-mcp-header").is_none());
        assert!(declaration["parameters"]["properties"]["query"].get("x-internal").is_none());
    }

    #[test]
    fn antigravity_builds_native_tool_parameters_schema() {
        let context = Context {
            tools: vec![crate::types::Tool::new(
                "lookup",
                "Look up a value",
                json!({
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$defs": {"unused": {"type": "string"}},
                    "x-mcp-header": true,
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": ["string", "null"],
                            "x-internal": "remove"
                        }
                    },
                    "required": ["query"]
                }),
            )],
            ..Context::default()
        };
        let model = Model {
            id: "gemini-3.5-flash-lite".into(),
            reasoning: true,
            ..Model::default()
        };
        let params = google::build_params(&model, &context, &StreamOptions::default(), false).unwrap();
        let (_, mut request) = google::to_wire(&params).unwrap();
        normalize_antigravity_tool_schemas(&mut request);

        let declaration = &request["tools"][0]["functionDeclarations"][0];
        assert!(declaration.get("parametersJsonSchema").is_none());
        assert_eq!(declaration["parameters"]["type"], "object");
        assert_eq!(declaration["parameters"]["properties"]["query"]["type"], "string");
        assert_eq!(declaration["parameters"]["properties"]["query"]["nullable"], true);
        assert!(declaration["parameters"].get("$schema").is_none());
        assert!(declaration["parameters"].get("$defs").is_none());
        assert!(declaration["parameters"].get("x-mcp-header").is_none());
        assert!(declaration["parameters"]["properties"]["query"].get("x-internal").is_none());
    }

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
    use crate::providers::mock_server::{MockResponse, MockServer, collect};
    use crate::types::{Message, StopReason};

    #[tokio::test]
    async fn handles_wrapped_antigravity_generate_content_response() {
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
        let mut server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::json(&wrapped),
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
        assert_eq!(load.body["metadata"]["ideType"], "ANTIGRAVITY");

        let generation = server.request().await;
        assert_eq!(generation.path, "/v1internal:generateContent");
        assert_eq!(generation.headers["accept"], "application/json");
        assert_eq!(generation.headers["content-type"], "application/json");
        assert!(
            generation.headers["user-agent"].contains("arch=amd64")
                || generation.headers["user-agent"].contains("arch=arm64")
        );
        assert_eq!(generation.headers["client-metadata"], CLIENT_METADATA);
        let envelope = generation.body;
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

#[cfg(test)]
mod google_search_tests {
    use super::*;
    use crate::providers::mock_server::{MockResponse, MockServer};

    fn native_model(server: &MockServer, id: &str) -> Model {
        Model {
            id: id.to_string(),
            name: id.to_string(),
            api: API.to_string(),
            provider: PROVIDER.to_string(),
            base_url: server.base_url.clone(),
            ..Model::default()
        }
    }

    fn grounded_response() -> Value {
        json!({
            "traceId": "search-trace-1",
            "response": {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{"text": "The current answer is supported by the search results."}]
                    },
                    "groundingMetadata": {
                        "webSearchQueries": ["current status of example project"],
                        "groundingChunks": [
                            {"web": {"uri": "https://example.org/status", "title": "Example status"}},
                            {"web": {"uri": "https://example.org/status", "title": "Duplicate URL"}},
                            {"web": {"uri": "https://docs.example.org/current", "title": "Current documentation"}}
                        ]
                    }
                }]
            }
        })
    }

    #[test]
    fn antigravity_does_not_promote_preferred_tool_schemas_to_validated_mode() {
        let mut context = Context::default();
        let mut preferred = crate::types::Tool::new("read", "Read a file", json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        }));
        preferred.constrained_sampling = Some(json!({"type": "json_schema", "strict": "prefer"}));
        context.tools.push(preferred);

        let adapted = antigravity_request_context(&context);
        assert!(context.tools[0].constrained_sampling.is_some(), "original context must remain unchanged");
        assert!(adapted.tools[0].constrained_sampling.is_none());

        let model = Model {
            id: "gemini-3-flash".into(),
            reasoning: true,
            ..Model::default()
        };
        let params = google::build_params(&model, &adapted, &StreamOptions::default(), false).unwrap();
        let (_, request) = google::to_wire(&params).unwrap();
        assert!(request.pointer("/toolConfig/functionCallingConfig/mode").is_none());
        assert_eq!(request["tools"][0]["functionDeclarations"][0]["name"], "read");
    }

    #[test]
    fn antigravity_preserves_explicitly_required_strict_tool_schemas() {
        let mut context = Context::default();
        let mut required = crate::types::Tool::new("custom", "Custom strict tool", json!({
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"]
        }));
        required.constrained_sampling = Some(json!({"type": "json_schema", "strict": "require"}));
        context.tools.push(required);

        let adapted = antigravity_request_context(&context);
        assert_eq!(
            adapted.tools[0].constrained_sampling,
            Some(json!({"type": "json_schema", "strict": "require"}))
        );
    }

    #[test]
    fn native_request_omits_catalogue_output_cap_unless_explicitly_set() {
        let mut implicit = json!({
            "model": "gemini-3.1-flash-lite",
            "config": {
                "maxOutputTokens": 65_536,
                "thinkingConfig": {"thinkingLevel": "MEDIUM"}
            }
        });
        remove_implicit_max_output_tokens(&mut implicit, false);
        assert!(implicit.pointer("/config/maxOutputTokens").is_none());
        assert_eq!(implicit.pointer("/config/thinkingConfig/thinkingLevel"), Some(&json!("MEDIUM")));

        let mut explicit = json!({"config": {"maxOutputTokens": 4096}});
        remove_implicit_max_output_tokens(&mut explicit, true);
        assert_eq!(explicit.pointer("/config/maxOutputTokens"), Some(&json!(4096)));
    }

    #[test]
    fn consumer_account_does_not_receive_explicit_project_override() {
        assert_eq!(
            project_hint_for_auth_method(Some("consumer"), Some("wrong-project".into())),
            None
        );
        assert_eq!(
            project_hint_for_auth_method(Some("enterprise"), Some("enterprise-project".into())),
            Some("enterprise-project".into())
        );
        assert_eq!(
            project_hint_for_auth_method(None, Some("configured-project".into())),
            None
        );
    }

    #[test]
    fn nested_model_catalog_exposes_search_capabilities() {
        assert_eq!(
            web_search_model_ids(&json!({
                "response": {
                    "webSearchModelIds": ["models/gemini-3.1-flash-lite"]
                }
            })),
            Some(vec!["gemini-3.1-flash-lite".into()])
        );
    }

    #[test]
    fn search_quota_exhaustion_is_not_retried_but_transient_429_is() {
        let quota = ProviderRequestError {
            status: Some(429),
            body: Some(r#"{"error":{"status":"RESOURCE_EXHAUSTED"}}"#.into()),
            ..ProviderRequestError::default()
        };
        assert!(!transient_search_error(&quota));

        let transient = ProviderRequestError {
            status: Some(429),
            body: Some("temporary rate limit".into()),
            ..ProviderRequestError::default()
        };
        assert!(transient_search_error(&transient));

        let wrapped = json!({
            "error": {
                "code": 429,
                "status": "Too Many Requests",
                "message": r#"{"error":{"status":"RESOURCE_EXHAUSTED"}}"#
            }
        });
        assert!(!json_search_failure(&wrapped).unwrap().transient);
    }

    #[tokio::test]
    async fn sends_gemma_google_search_payload_and_returns_only_grounded_sources() {
        let selected = "gemini-3.5-flash-lite";
        let server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::json(&json!({
                "webSearchModelIds": [selected, "gemini-3.1-flash-lite"]
            })),
            MockResponse::json(&grounded_response()),
        ])
        .await;
        let model = native_model(&server, selected);

        let result = google_search_with_env(
            &model,
            "test-antigravity-token",
            "current status of example project",
            CancellationToken::new(),
            Default::default(),
        )
        .await
        .unwrap();

        assert_eq!(result.search_model, selected);
        assert_eq!(result.query, "current status of example project");
        assert_eq!(result.search_queries, ["current status of example project"]);
        assert!(result.research.contains("The current answer is supported by the search results."));
        assert_eq!(result.sources.len(), 2);
        assert_eq!(result.sources[0].title, "Example status");
        assert_eq!(result.sources[0].uri, "https://example.org/status");
        assert_eq!(result.sources[1].uri, "https://docs.example.org/current");

        let requests = server.requests();
        assert_eq!(requests.len(), 3);
        assert_eq!(requests[0].path, "/v1internal:loadCodeAssist");
        assert_eq!(requests[0].headers["authorization"], "Bearer test-antigravity-token");
        assert_eq!(requests[1].path, "/v1internal:fetchAvailableModels");
        assert_eq!(requests[1].body["project"], "consumer-project");

        let search = &requests[2];
        assert_eq!(search.path, "/v1internal:generateContent");
        assert_eq!(search.headers["content-type"], "application/json");
        assert_eq!(search.headers["accept"], "application/json");
        assert_eq!(search.headers["authorization"], "Bearer test-antigravity-token");
        let envelope = &search.body;
        assert_eq!(envelope["project"], "consumer-project");
        assert_eq!(envelope["model"], selected);
        assert_eq!(envelope["requestType"], "agent");
        assert_eq!(envelope["userAgent"], "antigravity");
        let request_id = envelope["requestId"].as_str().unwrap();
        assert!(request_id.starts_with("agent-"));
        assert_eq!(request_id.len(), 38);
        assert!(request_id[6..].bytes().all(|byte| byte.is_ascii_hexdigit()));
        let payload = &envelope["request"];
        assert_eq!(payload["systemInstruction"]["role"], "user");
        assert_eq!(payload["tools"], json!([{"googleSearch": {}}]));
        assert_eq!(payload["toolConfig"]["includeServerSideToolInvocations"], true);
        assert!(payload.get("safetySettings").is_none());
        assert!(
            payload["contents"][0]["parts"][0]["text"].as_str().unwrap().contains("current status of example project")
        );
    }

    #[tokio::test]
    async fn other_providers_use_the_configured_search_model_before_account_fallbacks() {
        let server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::json(&json!({
                "webSearchModelIds": ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
            })),
            MockResponse::json(&grounded_response()),
        ])
        .await;
        let selected = Model {
            id: "gpt-test".into(),
            name: "GPT test".into(),
            api: "openai-responses".into(),
            provider: "openai".into(),
            base_url: "https://api.openai.com/v1".into(),
            ..Model::default()
        };
        let env = [
            ("AGY_CLOUD_CODE_URL".to_string(), server.base_url.clone()),
            ("MIRA_SEARCH_MODEL".to_string(), "gemini-3.5-flash-lite".to_string()),
        ]
        .into();

        let result = google_search_with_env(
            &selected,
            "test-antigravity-token",
            "current status of example project",
            CancellationToken::new(),
            env,
        )
        .await
        .unwrap();

        assert_eq!(result.search_model, "gemini-3.5-flash-lite");
        let requests = server.requests();
        assert_eq!(requests.len(), 3);
        assert_eq!(requests[2].body["model"], "gemini-3.5-flash-lite");
    }

    #[tokio::test]
    async fn does_not_return_model_text_without_google_grounding_metadata() {
        let ungrounded = json!({
            "response": {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{"text": "This looks like a plausible answer but has no source data."}]
                    }
                }]
            }
        });
        let server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::json(&json!({"webSearchModelIds": ["gemini-3.5-flash-lite"]})),
            MockResponse::json(&ungrounded),
        ])
        .await;
        let model = native_model(&server, "gemini-3.5-flash-lite");

        let error = google_search_with_env(
            &model,
            "test-antigravity-token",
            "anything current",
            CancellationToken::new(),
            Default::default(),
        )
        .await
        .unwrap_err();

        assert!(error.contains("no Google Search grounding metadata"));
        assert_eq!(server.requests().len(), 3);
    }

    #[tokio::test]
    async fn explicit_empty_search_model_allowlist_fails_without_generation() {
        let server = MockServer::sequence(vec![
            MockResponse::json(&json!({"cloudaicompanionProject": "consumer-project"})),
            MockResponse::json(&json!({"webSearchModelIds": []})),
        ])
        .await;
        let model = native_model(&server, "gemini-3.5-flash-lite");

        let error = google_search_with_env(
            &model,
            "test-antigravity-token",
            "anything current",
            CancellationToken::new(),
            Default::default(),
        )
        .await
        .unwrap_err();

        assert!(error.contains("did not advertise any Search-capable"));
        assert_eq!(server.requests().len(), 2);
    }
}
