# VS Code Workspace：一个窗口打开多个项目

> Codex(6.3 Astra)，人工审查

VS Code 的多根工作区可以在同一个窗口中打开多个文件夹。下面以同级目录 `frontend` 和 `backend` 为例。

## 创建工作区

1. 打开 `frontend`，点击「文件 → 将文件夹添加到工作区…」，选择 `backend`。
2. 点击「文件 → 将工作区另存为…」，把 `demo.code-workspace` 保存到两个项目的共同父目录。
3. 下次通过「文件 → 从文件打开工作区…」打开它。按 `⌘ ⇧ F` 可同时搜索两个项目，Git 仍按仓库分别提交。

## 让终端标签显示项目名

按 `⌘ ⇧ P`，执行 `Workspaces: Open Workspace Configuration File`，编辑工作区配置。

```json
{
  "folders": [
    { "name": "前端", "path": "frontend" },
    { "name": "后端", "path": "backend" }
  ],
  "settings": {
    "terminal.integrated.tabs.enabled": true,
    "terminal.integrated.tabs.hideCondition": "never",
    "terminal.integrated.tabs.title": "${workspaceFolderName}",
    "terminal.integrated.tabs.description": "${process}"
  }
}
```

`path` 相对于工作区文件，`name` 是显示名。分别右键两个项目根目录，选择「在集成终端中打开」，标签会显示「前端」「后端」，旁边是当前进程名。

**标签取自终端启动时的项目。** 执行 `cd` 后，用 `pwd` 确认当前目录。
