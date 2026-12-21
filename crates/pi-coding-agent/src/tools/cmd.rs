//! Native Windows Command Prompt tool. It shares the shell process runner but never launches Bash.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;

use super::shell::{SessionEnvironmentFn, ShellSpawnHook, ShellTool, ShellToolConfig};
use super::shell_process::{LocalShellOperations, ShellExecError, ShellExecOptions, ShellOperations, cmd_shell_config};

pub const CMD_TOOL_CONFIG: ShellToolConfig = ShellToolConfig {
    name: "cmd",
    label: "cmd",
    shell_name: "Windows CMD",
    prompt: "C>",
    prompt_snippet: "Execute native Windows Command Prompt commands (dir, copy, where, batch files)",
    prompt_guidelines: &[
        "This tool runs directly in cmd.exe, not through Bash.",
        "Use CMD syntax such as dir, copy, set, and where; do not use PowerShell or POSIX syntax.",
    ],
    temp_file_prefix: "pi-cmd",
};

/// The native Windows CMD tool. Built by [`ShellTool::cmd`].
pub type CmdTool = ShellTool;

/// Options of the CMD tool.
#[derive(Clone)]
pub struct CmdToolOptions {
    /// Runs the commands. Default: local cmd.exe; custom operations may provide another host.
    pub operations: Option<Arc<dyn ShellOperations>>,
    pub expose_session_environment: bool,
    pub spawn_hook: Option<ShellSpawnHook>,
    pub session_environment: Option<SessionEnvironmentFn>,
}

impl Default for CmdToolOptions {
    fn default() -> Self {
        Self {
            operations: None,
            expose_session_environment: true,
            spawn_hook: None,
            session_environment: None,
        }
    }
}

/// Local native Windows Command Prompt. Fails on non-Windows systems.
#[derive(Clone)]
pub struct LocalCmdOperations {
    inner: LocalShellOperations,
}

impl Default for LocalCmdOperations {
    fn default() -> Self {
        Self { inner: LocalShellOperations::new("cmd.exe", cmd_shell_config) }
    }
}

#[async_trait]
impl ShellOperations for LocalCmdOperations {
    async fn exec(&self, command: &str, cwd: &Path, options: ShellExecOptions) -> Result<Option<i32>, ShellExecError> {
        self.inner.exec(command, cwd, options).await
    }
}

impl ShellTool {
    pub fn cmd(cwd: PathBuf, options: CmdToolOptions) -> Self {
        let operations = options.operations.unwrap_or_else(|| Arc::new(LocalCmdOperations::default()));
        let mut tool = Self::with_config(cwd, CMD_TOOL_CONFIG, operations);
        tool.expose_session_environment = options.expose_session_environment;
        tool.spawn_hook = options.spawn_hook;
        tool.session_environment = options.session_environment;
        tool
    }
}
