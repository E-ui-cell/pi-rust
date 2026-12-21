//! Native Google Search grounding through the signed-in Antigravity Code Assist account.

use std::sync::Weak;

use anyhow::anyhow;
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolContext, ToolUpdateCallback};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::super::AgentSession;
use pi_ai::providers::antigravity_native::{self, PROVIDER};

pub(crate) struct GoogleSearchTool {
    session: Weak<AgentSession>,
}

impl GoogleSearchTool {
    pub(crate) fn new(session: Weak<AgentSession>) -> Self {
        Self { session }
    }
}

#[async_trait]
impl AgentTool for GoogleSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web with Google Search grounding. Use for current or recent information, when facts need verification, and when source URLs are needed. Returns a research brief with Google's actual search queries and grounded source URLs."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Focused search question. Include relevant names, dates, and context."
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(
        &self,
        _tool_call_id: &str,
        _args: Value,
        _cancel: CancellationToken,
        _on_update: ToolUpdateCallback,
    ) -> anyhow::Result<AgentToolResult> {
        Err(anyhow!("web_search requires an active agent turn with a selected model"))
    }

    async fn execute_with_context(
        &self,
        context: &ToolContext,
        args: Value,
        cancel: CancellationToken,
        _on_update: ToolUpdateCallback,
    ) -> anyhow::Result<AgentToolResult> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|query| !query.is_empty())
            .ok_or_else(|| anyhow!("web_search requires a non-empty query"))?;
        let session = self.session.upgrade().ok_or_else(|| anyhow!("The pi session has ended"))?;
        let token = session
            .model_runtime()
            .api_key_for(PROVIDER)
            .await
            .ok_or_else(|| anyhow!("Web search requires Google Antigravity OAuth. Sign in to google-antigravity-native and retry."))?;
        let model = context.model().ok_or_else(|| anyhow!("web_search requires a selected chat model"))?;
        let result = antigravity_native::google_search(model, &token, query, cancel)
            .await
            .map_err(anyhow::Error::msg)?;

        let details = json!({
            "query": result.query,
            "searchModel": result.search_model,
            "searchQueries": result.search_queries,
            "sources": result.sources.iter().map(|source| json!({
                "title": source.title,
                "uri": source.uri
            })).collect::<Vec<_>>(),
            "grounded": true
        });
        Ok(AgentToolResult::text(result.research).with_details(details))
    }
}
