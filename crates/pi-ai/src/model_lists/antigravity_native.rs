//! Dynamic model discovery for the native Google Antigravity Code Assist provider.
//!
//! This mirrors Agy Open Astra's loadCodeAssist -> fetchAvailableModels flow. The account
//! credential is the OAuth access token; it is never written into the model catalogue.

use std::collections::HashSet;

use serde_json::{Value, json};

use super::{MODEL_LIST_TIMEOUT, ModelListContext, Personalized};
use crate::auth::oauth::{current_external_access_token, external_auth_method};
use crate::providers::antigravity_acp::with_levels;
use crate::providers::antigravity_native::{
    API_CLIENT, CLIENT_METADATA, antigravity_user_agent, cached_code_assist_project,
    project_hint_for_auth_method, remember_code_assist_project, remember_search_model_ids,
    web_search_model_ids,
};
use crate::types::Model;

const PROVIDER: &str = "google-antigravity-native";
const DEFAULT_ENDPOINT: &str = "https://daily-cloudcode-pa.googleapis.com/v1internal";
#[derive(Default)]
struct ListedModel {
    id: String,
    name: Option<String>,
    model_type: Option<String>,
    input: Option<Vec<String>>,
    output: Option<Vec<String>>,
    context_window: Option<u64>,
    max_tokens: Option<u64>,
    reasoning: Option<bool>,
    reasoning_efforts: Vec<String>,
}

fn endpoint(context: &ModelListContext, catalog: &[Model]) -> String {
    let configured = ["CLOUD_CODE_URL", "AGY_CLOUD_CODE_URL", "CODE_ASSIST_ENDPOINT"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|value| !value.trim().is_empty()))
        .or_else(|| context.base_url.as_deref().filter(|value| !value.trim().is_empty()).map(str::to_string))
        .or_else(|| {
            catalog
                .iter()
                .find(|model| model.provider == PROVIDER)
                .map(|model| model.base_url.clone())
                .filter(|value| !value.trim().is_empty())
        })
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());
    let configured = configured.trim().trim_end_matches('/');
    if configured.ends_with("/v1internal") { configured.to_string() } else { format!("{configured}/v1internal") }
}

fn project_hint() -> Option<String> {
    ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT_ID"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|value| !value.trim().is_empty()))
}

fn headers(token: &str) -> Vec<(&'static str, String)> {
    vec![
        ("content-type", "application/json".to_string()),
        ("accept", "application/json".to_string()),
        ("authorization", format!("Bearer {token}")),
        ("user-agent", antigravity_user_agent()),
        ("x-goog-api-client", API_CLIENT.to_string()),
        ("client-metadata", CLIENT_METADATA.to_string()),
    ]
}

/// POST one Code Assist RPC. A rejected credential/route leaves the bundled or cached list intact.
async fn code_assist_post(
    context: &ModelListContext,
    token: &str,
    endpoint: &str,
    method: &str,
    body: Value,
) -> Result<Option<Value>, String> {
    let url = format!("{endpoint}:{method}");
    let mut request = context.client.post(&url);
    for (name, value) in headers(token) {
        request = request.header(name, value);
    }
    request = request.json(&body);

    let exchange = async {
        let response = request.send().await.map_err(|error| error.to_string())?;
        let status = response.status();
        let bytes = response.bytes().await.map_err(|error| error.to_string())?;
        Ok::<_, String>((status, bytes))
    };
    let (status, bytes) = tokio::select! {
        () = context.cancel.cancelled() => return Err(format!("Antigravity {method} request was cancelled")),
        result = tokio::time::timeout(MODEL_LIST_TIMEOUT, exchange) => {
            result.map_err(|_| format!("Antigravity {method} request timed out"))?
                .map_err(|error| format!("Antigravity {method} request failed: {error}"))?
        }
    };

    if matches!(status.as_u16(), 401 | 403 | 404) {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(format!("Antigravity {method} returned {}: {}", status, String::from_utf8_lossy(&bytes).trim()));
    }
    serde_json::from_slice(&bytes).map(Some).map_err(|error| format!("Decode Antigravity {method} response: {error}"))
}

fn string_field(object: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        object.get(*key).and_then(Value::as_str).map(str::trim).filter(|value| !value.is_empty()).map(str::to_string)
    })
}

fn u64_field(object: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|key| {
        object.get(*key).and_then(|value| {
            value.as_u64().or_else(|| value.as_i64().filter(|number| *number >= 0).map(|number| number as u64))
        })
    })
}

fn string_array(value: Option<&Value>) -> Option<Vec<String>> {
    let values = value?.as_array()?;
    let strings: Vec<String> = values
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect();
    (!strings.is_empty()).then_some(strings)
}

fn effort_values(object: &serde_json::Map<String, Value>) -> Vec<String> {
    for key in ["supportedReasoningEfforts", "supportedReasoningLevels", "supportedThinkingLevels", "reasoningEfforts"]
    {
        let Some(values) = object.get(key).and_then(Value::as_array) else { continue };
        let result: Vec<String> = values
            .iter()
            .filter_map(|value| {
                if let Some(level) = value.as_str() {
                    let level = level.trim();
                    return (!level.is_empty()).then(|| level.to_string());
                }
                let detail = value.as_object()?;
                string_field(detail, &["reasoningEffort", "effort", "level", "value"])
            })
            .collect();
        if !result.is_empty() {
            return result;
        }
    }
    Vec::new()
}

fn normalize_model_id(value: &str) -> Option<String> {
    let id = value.trim().strip_prefix("models/").unwrap_or(value.trim()).trim();
    if id.is_empty() || id.chars().any(char::is_whitespace) {
        return None;
    }
    if !id.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.' | '/')) {
        return None;
    }
    Some(id.to_string())
}

fn listed_model(value: &Value, map_key: Option<&str>) -> Option<ListedModel> {
    if let Some(text) = value.as_str() {
        let id = map_key.and_then(normalize_model_id).or_else(|| normalize_model_id(text))?;
        return Some(ListedModel { name: None, id, ..ListedModel::default() });
    }
    let object = value.as_object()?;
    let raw_id = map_key.map(str::to_string).or_else(|| {
        string_field(object, &["catalogId", "catalogID", "modelId", "modelID", "id", "slug", "model", "name"])
    })?;
    let id = normalize_model_id(&raw_id)?;
    let name =
        string_field(object, &["displayName", "display_name", "label", "title", "name"]).filter(|value| value != &id);
    let model_type = string_field(object, &["type", "modelType", "model_type"]);
    let input = string_array(object.get("input").or_else(|| object.get("inputModalities")));
    let output = string_array(object.get("output").or_else(|| object.get("outputModalities")));
    let context_window =
        u64_field(object, &["contextWindow", "context_window", "inputTokenLimit", "contextWindowTokens"]);
    let max_tokens = u64_field(object, &["maxTokens", "max_tokens", "outputTokenLimit"]);
    let reasoning = object.get("reasoning").and_then(Value::as_bool);
    Some(ListedModel {
        id,
        name,
        model_type,
        input,
        output,
        context_window,
        max_tokens,
        reasoning,
        reasoning_efforts: effort_values(object),
    })
}

fn decode_catalog(value: &Value) -> Result<Vec<ListedModel>, String> {
    let envelope = value.as_object().ok_or_else(|| "Antigravity model catalogue is not an object".to_string())?;
    for key in ["models", "modelInfos", "availableModels", "availableModelInfos"] {
        let Some(payload) = envelope.get(key) else { continue };
        let mut result = Vec::new();
        match payload {
            Value::Array(items) => {
                result.extend(items.iter().filter_map(|item| listed_model(item, None)));
            }
            Value::Object(items) => {
                result.extend(items.iter().filter_map(|(id, item)| listed_model(item, Some(id))));
            }
            _ => continue,
        }
        let mut seen = HashSet::new();
        result.retain(|model| seen.insert(model.id.clone()));
        result.sort_by_key(|model| model.id.to_ascii_lowercase());
        if !result.is_empty() {
            return Ok(result);
        }
    }
    Err("Antigravity returned no selectable models in models/modelInfos/availableModels".into())
}

/// Agy's own client hides internal helper models (Tab completion, autocomplete and similar
/// `model_`/`chat_`/`tab_` ids) from the model picker. Sending them chat turns fails at the
/// API, so they are kept out of the selectable chat catalogue. Classifier models are not
/// generation models either.
fn is_chat_selectable(listed: &ListedModel) -> bool {
    let id = listed.id.to_ascii_lowercase();
    let internal = ["model_", "chat_", "tab_"].iter().any(|prefix| id.starts_with(prefix));
    !internal && listed.model_type.as_deref() != Some("classifier")
}

fn model_from_listing(listed: &ListedModel, catalog: &[Model], endpoint: &str) -> Option<Model> {
    let template = catalog
        .iter()
        .find(|model| model.id == listed.id)
        .or_else(|| catalog.iter().find(|model| model.model_type.as_deref().unwrap_or("chat") == "chat"))?;
    let mut model = template.clone();
    model.id = listed.id.clone();
    model.name = listed.name.clone().unwrap_or_else(|| listed.id.clone());
    model.api = "google-generative-ai".into();
    model.provider = PROVIDER.into();
    model.base_url = endpoint.to_string();

    if let Some(model_type) =
        listed.model_type.as_deref().filter(|model_type| matches!(*model_type, "chat" | "image" | "classifier"))
    {
        model.model_type = Some(model_type.to_string());
    }
    if let Some(input) = &listed.input {
        model.input = input.clone();
    }
    if let Some(output) = &listed.output {
        model.output = Some(output.clone());
    }
    if let Some(context_window) = listed.context_window {
        if context_window > 0 {
            model.context_window = context_window;
        }
    }
    if let Some(max_tokens) = listed.max_tokens {
        if max_tokens > 0 {
            model.max_tokens = max_tokens;
        }
    }
    if let Some(reasoning) = listed.reasoning {
        model.reasoning = reasoning;
        if !reasoning {
            model.thinking_level_map = None;
        }
    }
    if !listed.reasoning_efforts.is_empty() {
        model = with_levels(model, &listed.reasoning_efforts);
    }
    Some(model)
}

/// Refresh the provider's model list using its account OAuth token and Code Assist RPCs.
pub(crate) async fn personalize_antigravity_native_catalog(
    catalog: Vec<Model>,
    context: &ModelListContext,
) -> Result<Personalized, String> {
    // Match native generation: use the current shared Agy token when available, and fall back
    // to the credential resolved by Pi when the Agy token file is absent.
    let external_token = current_external_access_token(context.cancel.clone())
        .await
        .map_err(|error| error.to_string())?;
    let token = external_token.as_deref().or_else(|| context.key());
    let Some(token) = token else {
        return Ok(Personalized::Models(catalog));
    };
    let endpoint = endpoint(context, &catalog);
    let project_override = project_hint_for_auth_method(external_auth_method().as_deref(), project_hint());
    let mut metadata = json!({
        "ideType": "ANTIGRAVITY",
        "platform": "PLATFORM_UNSPECIFIED",
        "pluginType": "GEMINI"
    });
    let mut load_body = json!({"metadata": metadata});
    if let Some(project) = project_override.as_deref() {
        load_body["cloudaicompanionProject"] = json!(project);
        metadata["duetProject"] = json!(project);
        load_body["metadata"] = metadata;
    }

    let project = if let Some(project) = cached_code_assist_project(&endpoint, token, project_override.as_deref()) {
        project
    } else {
        let Some(loaded) = code_assist_post(context, token, &endpoint, "loadCodeAssist", load_body).await? else {
            return Ok(Personalized::Models(catalog));
        };
        let project = loaded
            .get("cloudaicompanionProject")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|project| !project.is_empty())
            .map(str::to_string)
            .or(project_override.clone())
            .ok_or_else(|| {
                "Antigravity loadCodeAssist did not return cloudaicompanionProject; configure GOOGLE_CLOUD_PROJECT for an enterprise account.".to_string()
            })?;
        remember_code_assist_project(&endpoint, token, project_override.as_deref(), &project);
        project
    };

    let Some(available) =
        code_assist_post(context, token, &endpoint, "fetchAvailableModels", json!({"project": project})).await?
    else {
        return Ok(Personalized::Models(catalog));
    };
    remember_search_model_ids(&endpoint, token, project_override.as_deref(), web_search_model_ids(&available));

    let listed = decode_catalog(&available)?;
    let models: Vec<Model> = listed
        .iter()
        .filter(|listed| is_chat_selectable(listed))
        .filter_map(|listed| model_from_listing(listed, &catalog, &endpoint))
        .collect();
    if models.is_empty() {
        return Ok(Personalized::Models(catalog));
    }
    Ok(Personalized::Models(models))
}

#[cfg(test)]
mod tests {
    use super::super::AccountModelList;
    use super::*;
    use crate::providers::antigravity_native::cached_search_model_ids;
    use crate::providers::http_mock::{Reply, RouteServer};

    fn native_catalog() -> Vec<Model> {
        let models: Vec<Model> = serde_json::from_str(include_str!("../../models.extra.json")).unwrap();
        models.into_iter().filter(|model| model.provider == PROVIDER).collect()
    }

    fn context(server: &RouteServer, token: Option<&str>) -> ModelListContext {
        ModelListContext {
            base_url: Some(server.base_url.clone()),
            client: reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap(),
            ..ModelListContext::new(token.map(str::to_string))
        }
    }

    #[tokio::test]
    async fn fetches_the_account_models_through_code_assist_and_keeps_model_metadata() {
        let server = RouteServer::start(|request| {
            if request.path == "/v1internal:loadCodeAssist" {
                Reply::json(200, &json!({"cloudaicompanionProject": "consumer-project"}))
            } else {
                Reply::json(
                    200,
                    &json!({
                        "webSearchModelIds": ["gemini-3.1-flash-lite", "models/gemini-3.5-flash-lite"],
                        "models": [
                            {
                                "id": "gemini-3.5-flash-lite",
                                "displayName": "Gemini 3.5 Flash Lite",
                                "inputTokenLimit": 1_500_000,
                                "outputTokenLimit": 65_536,
                                "supportedReasoningEfforts": [{"effort": "low"}, {"effort": "extra_high"}]
                            },
                            {
                                "id": "gemini-3.1-flash-image",
                                "displayName": "Gemini 3.1 Flash Image",
                                "type": "image"
                            },
                            {"id": "new-antigravity-chat", "displayName": "New Antigravity Chat"}
                        ]
                    }),
                )
            }
        })
        .await;

        let catalog = native_catalog();
        let Personalized::Models(models) = AccountModelList::AntigravityNative
            .personalize(catalog, &context(&server, Some("antigravity-access-token")))
            .await
            .unwrap()
        else {
            panic!("expected refreshed models");
        };

        assert_eq!(
            models.iter().map(|model| model.id.as_str()).collect::<Vec<_>>(),
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-image", "new-antigravity-chat"]
        );
        let flash = &models[0];
        assert_eq!(flash.api, "google-generative-ai");
        assert_eq!(flash.provider, PROVIDER);
        assert_eq!(flash.base_url, format!("{}/v1internal", server.base_url));
        assert_eq!(flash.context_window, 1_500_000);
        assert_eq!(flash.max_tokens, 65_536);
        assert_eq!(flash.thinking_level_map.as_ref().unwrap()["low"].as_deref(), Some("low"));
        assert_eq!(flash.thinking_level_map.as_ref().unwrap()["xhigh"].as_deref(), Some("extra_high"));

        let image = &models[1];
        assert_eq!(image.model_type.as_deref(), Some("image"));
        assert_eq!(image.output.as_deref(), Some(&["image".to_string(), "text".to_string()][..]));

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].path, "/v1internal:loadCodeAssist");
        assert_eq!(requests[0].headers["authorization"], "Bearer antigravity-access-token");
        assert_eq!(requests[0].headers["client-metadata"], CLIENT_METADATA);
        assert_eq!(requests[0].json()["metadata"]["ideType"], "ANTIGRAVITY");
        assert_eq!(requests[1].path, "/v1internal:fetchAvailableModels");
        assert_eq!(requests[1].json()["project"], "consumer-project");
        assert_eq!(
            cached_search_model_ids(&format!("{}/v1internal", server.base_url), "antigravity-access-token", None),
            Some(Some(vec!["gemini-3.1-flash-lite".into(), "gemini-3.5-flash-lite".into()]))
        );
    }

    #[tokio::test]
    async fn missing_credentials_or_rejected_rpc_keep_the_bundled_catalogue() {
        let catalog = native_catalog();
        let server = RouteServer::start(|_| Reply::json(404, &json!({"error": "not available"}))).await;
        let untouched = AccountModelList::AntigravityNative
            .personalize(catalog.clone(), &context(&server, None))
            .await
            .unwrap()
            .into_models();
        assert_eq!(untouched, catalog);
        assert!(server.requests().is_empty());

        let untouched = AccountModelList::AntigravityNative
            .personalize(catalog.clone(), &context(&server, Some("expired-token")))
            .await
            .unwrap()
            .into_models();
        assert_eq!(untouched, catalog);
        assert_eq!(server.requests()[0].path, "/v1internal:loadCodeAssist");
    }

    #[test]
    fn decodes_model_maps_and_preserves_explicit_tab_model_ids() {
        let catalogue = json!({
            "availableModels": {
                "tab_flash_lite_preview": {"displayName": "Tab Flash Lite Preview"},
                "gemini-4-hydrogen-high": {
                    "displayName": "Gemini 4 Hydrogen High",
                    "supportedThinkingLevels": ["high", "extra-high"],
                    "inputTokenLimit": 2_097_152
                }
            }
        });
        let models = decode_catalog(&catalogue).unwrap();
        assert_eq!(
            models.iter().map(|model| model.id.as_str()).collect::<Vec<_>>(),
            ["tab_flash_lite_preview", "gemini-4-hydrogen-high"]
        );
        assert_eq!(models[1].reasoning_efforts, ["high", "extra-high"]);
        assert_eq!(models[1].context_window, Some(2_097_152));
    }

    #[test]
    fn preserves_all_account_advertised_model_ids_without_local_label_filters() {
        let catalogue = json!({
            "models": [
                {"id": "gemini-3.5-flash-lite", "displayName": "Gemini 3.5 Flash Lite"},
                {"id": "helper-preview", "displayName": "Chat Helper Preview"},
                {"id": "tab_flash_lite_preview", "displayName": "Tab Flash Lite Preview"}
            ]
        });
        let models = decode_catalog(&catalogue).unwrap();
        assert_eq!(
            models.iter().map(|model| model.id.as_str()).collect::<Vec<_>>(),
            ["gemini-3.5-flash-lite", "helper-preview", "tab_flash_lite_preview"]
        );
    }

    #[test]
    fn chat_picker_hides_internal_tab_and_helper_models() {
        let catalogue = json!({
            "models": [
                {"id": "gemini-3.5-flash-lite", "displayName": "Gemini 3.5 Flash Lite"},
                {"id": "tab_flash_lite_preview", "displayName": "Tab Flash Lite Preview"},
                {"id": "model_helper_x", "displayName": "Helper"},
                {"id": "chat_summarizer", "displayName": "Summarizer"}
            ]
        });
        let listed = decode_catalog(&catalogue).unwrap();
        let selectable: Vec<&str> =
            listed.iter().filter(|model| is_chat_selectable(model)).map(|model| model.id.as_str()).collect();
        assert_eq!(selectable, ["gemini-3.5-flash-lite"]);
    }
}
