"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");

const AEL_VERSION = "2.5.2";
const DOCS_URL = "https://github.com/prannesshkva/ael";

/**
 * Resolve the primary workspace folder path, if any.
 * @returns {string | undefined}
 */
function getWorkspaceDir() {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders || folders.length === 0) {
    return undefined;
  }
  return folders[0].uri.fsPath;
}

/**
 * Build the launcher command + args based on user configuration.
 * @param {string | undefined} workspaceDir
 * @param {boolean} useVscodeVar
 */
function buildServerSpec(workspaceDir, useVscodeVar) {
  const cfg = vscode.workspace.getConfiguration("ael");
  const launcher = cfg.get("launcher", "uvx");
  const remoteUrl = cfg.get("remoteUrl", "http://localhost:8000/mcp");
  const autoIndex = cfg.get("autoIndexWorkspace", true);

  if (launcher === "remote") {
    return { kind: "http", url: remoteUrl };
  }

  const dirArg = autoIndex
    ? useVscodeVar
      ? "${workspaceFolder}"
      : workspaceDir
    : undefined;

  let command = "uvx";
  let args = ["--from", "ael-engine", "ael", "mcp"];

  if (launcher === "ael") {
    command = "ael";
    args = ["mcp"];
  } else if (launcher === "python") {
    command = process.platform === "win32" ? "python" : "python3";
    args = ["-m", "ael_engine.cli", "mcp"];
  }

  if (dirArg) {
    args.push("--dir", dirArg);
  }

  return { kind: "stdio", command, args };
}

/**
 * Safely read and merge a JSON MCP config file (.vscode/mcp.json or .cursor/mcp.json).
 * @param {string} targetFile
 * @param {"servers" | "mcpServers"} rootKey
 * @param {boolean} includeTypeField
 * @param {boolean} useVscodeVar
 */
async function writeMcpConfigFile(targetFile, rootKey, includeTypeField, useVscodeVar) {
  const workspaceDir = getWorkspaceDir();
  if (!workspaceDir) {
    vscode.window.showWarningMessage(
      "Ael: Open a workspace folder first so Ael can write the MCP configuration."
    );
    return;
  }

  const fullPath = path.join(workspaceDir, targetFile);
  const dirPath = path.dirname(fullPath);

  let existing = {};
  if (fs.existsSync(fullPath)) {
    try {
      const raw = fs.readFileSync(fullPath, "utf8").trim();
      if (raw) {
        existing = JSON.parse(raw);
      }
    } catch (err) {
      vscode.window.showErrorMessage(
        `Ael: Could not parse existing ${targetFile} (${err.message}). Fix JSON syntax and retry.`
      );
      return;
    }
  } else {
    fs.mkdirSync(dirPath, { recursive: true });
  }

  if (typeof existing !== "object" || existing === null || Array.isArray(existing)) {
    existing = {};
  }
  if (
    typeof existing[rootKey] !== "object" ||
    existing[rootKey] === null ||
    Array.isArray(existing[rootKey])
  ) {
    existing[rootKey] = {};
  }

  const spec = buildServerSpec(workspaceDir, useVscodeVar);
  if (spec.kind === "http") {
    existing[rootKey].ael = includeTypeField
      ? { type: "http", url: spec.url }
      : { url: spec.url };
  } else {
    existing[rootKey].ael = includeTypeField
      ? { type: "stdio", command: spec.command, args: spec.args }
      : { command: spec.command, args: spec.args };
  }

  fs.writeFileSync(fullPath, JSON.stringify(existing, null, 2) + "\n", "utf8");

  const doc = await vscode.workspace.openTextDocument(fullPath);
  await vscode.window.showTextDocument(doc);
  vscode.window.showInformationMessage(
    `Ael ISOM-R2 MCP configured in ${targetFile}. Reload MCP servers if needed.`
  );
}

/**
 * Register VS Code's native MCP Server Definition Provider (VS Code >= 1.101).
 * Fails silently on older editors or forks (e.g. Cursor) where the API is absent.
 * @param {vscode.ExtensionContext} context
 */
function registerNativeMcpProvider(context) {
  if (
    !vscode.lm ||
    typeof vscode.lm.registerMcpServerDefinitionProvider !== "function"
  ) {
    return;
  }

  const didChangeEmitter = new vscode.EventEmitter();
  context.subscriptions.push(didChangeEmitter);

  const provider = {
    onDidChangeMcpServerDefinitions: didChangeEmitter.event,
    provideMcpServerDefinitions() {
      const spec = buildServerSpec(getWorkspaceDir(), false);
      if (spec.kind === "http" && typeof vscode.McpHttpServerDefinition === "function") {
        return [
          new vscode.McpHttpServerDefinition(
            "Ael ISOM-R2 Memory (Remote)",
            vscode.Uri.parse(spec.url),
            {},
            AEL_VERSION
          ),
        ];
      }
      if (typeof vscode.McpStdioServerDefinition === "function") {
        return [
          new vscode.McpStdioServerDefinition(
            "Ael ISOM-R2 Memory",
            spec.command,
            spec.args,
            {},
            AEL_VERSION
          ),
        ];
      }
      return [];
    },
  };

  context.subscriptions.push(
    vscode.lm.registerMcpServerDefinitionProvider("ael.mcpServerProvider", provider)
  );

  context.subscriptions.push(
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("ael")) {
        didChangeEmitter.fire();
      }
    }),
    vscode.workspace.onDidChangeWorkspaceFolders(() => {
      didChangeEmitter.fire();
    })
  );
}

/**
 * @param {vscode.ExtensionContext} context
 */
function activate(context) {
  registerNativeMcpProvider(context);

  const cmdVscode = vscode.commands.registerCommand("ael.configureVscodeMcp", () =>
    writeMcpConfigFile(".vscode/mcp.json", "servers", true, true)
  );

  const cmdCursor = vscode.commands.registerCommand("ael.configureCursorMcp", () =>
    writeMcpConfigFile(".cursor/mcp.json", "mcpServers", false, false)
  );

  const cmdServe = vscode.commands.registerCommand("ael.startProxyServer", () => {
    const workspaceDir = getWorkspaceDir();
    const cfg = vscode.workspace.getConfiguration("ael");
    const launcher = cfg.get("launcher", "uvx");
    const dirFlag = workspaceDir ? ` --dir "${workspaceDir}"` : "";

    let cmd = `uvx --from ael-engine ael serve --port 8000${dirFlag}`;
    if (launcher === "ael") {
      cmd = `ael serve --port 8000${dirFlag}`;
    } else if (launcher === "python") {
      const py = process.platform === "win32" ? "python" : "python3";
      cmd = `${py} -m ael_engine.cli serve --port 8000${dirFlag}`;
    }

    const term = vscode.window.createTerminal("Ael ISOM-R2 Server");
    term.show();
    term.sendText(cmd);
  });

  const cmdDocs = vscode.commands.registerCommand("ael.openDocs", () => {
    vscode.env.openExternal(vscode.Uri.parse(DOCS_URL));
  });

  const statusBar = vscode.window.createStatusBarItem(
    vscode.StatusBarAlignment.Right,
    100
  );
  statusBar.text = "$(database) Ael";
  statusBar.tooltip = "Ael ISOM-R2 Long-Context Memory (Click to configure MCP)";
  statusBar.command = "ael.configureVscodeMcp";

  const syncStatusBar = () => {
    const show = vscode.workspace.getConfiguration("ael").get("showStatusBar", true);
    if (show) {
      statusBar.show();
    } else {
      statusBar.hide();
    }
  };
  syncStatusBar();

  context.subscriptions.push(
    cmdVscode,
    cmdCursor,
    cmdServe,
    cmdDocs,
    statusBar,
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("ael.showStatusBar")) {
        syncStatusBar();
      }
    })
  );
}

function deactivate() {}

module.exports = {
  activate,
  deactivate,
};
