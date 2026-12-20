# Golemon Blogs 前端维护指南

工程位于 `.github/blog-app`，由 React、Vite 和 Three.js 构建，发布到 GitHub Pages 的 `/glm-blogs/` 子路径。[前端 README](README.md) 说明运行、测试和发布步骤，[页面设计与实现](../../notes/golemon-blogs页面.md) 说明界面和数据如何配合。

## 工作目录和生成文件

1. 所有 `pnpm` 命令都在 `.github/blog-app` 下运行。仓库根目录没有 `package.json`。
2. 不要手改 `src/generated/blog-data.ts`。修改笔记或 [generate-blog-data.py](scripts/generate-blog-data.py) 后，在前端目录执行 `python3 scripts/generate-blog-data.py`。也可用 `node scripts/generate-data.mjs` 自动选择 Python 并启用 UTF-8。
3. `pnpm dev` 不会重新扫描 Markdown。`pnpm build` 通过 `prebuild` 生成数据，再运行 `tsc --noEmit` 和 Vite。代码改动后用它验证类型和构建。
4. 脚本还会生成 `public/directory.html`，并将 `src/generated/contributions.json` 复制到 `public/contributions.json`。贡献快照由 `pnpm sync:contributions` 更新，普通构建使用已有快照。

## 目录、书架和最近更新

在 [生成脚本](scripts/generate-blog-data.py) 中按相对仓库根目录的路径配置，分隔符使用 `/`。

| 任务 | 实现 |
|---|---|
| 选择公开文章 | `is_markdown_file()` 和 `is_ignored_rel_path()` 排除 README、`dist` 和点开头的路径段。`EXCLUDED_PATHS` 隐藏文件或整个目录，`INCLUDE_ONLY` 只保留指定目录中的允许项，不能恢复已排除路径 |
| 更改分类和顺序 | `CATEGORY_ORDER` 指定 `aicode / llm / ml / backend / tools / notes` 的先后顺序。`CATEGORY_OVERRIDES` 把 `skills/index.md` 放到 `aicode`，保留真实文件路径和 GitHub 链接 |
| 修改排布 | [shelf-layout.ts](src/lib/shelf-layout.ts) 每层最多五本，六个分类为两排各三本。同步检查 [布局测试](scripts/shelf-layout.test.mjs) |
| 修改更新板条数 | 同时检查 `build_recent_files()` 中的 `len(rows) >= 5` 与场景的 `recentFiles.slice(0, 5)` |
| 调整更新标记 | `file_history()` 从 Git 取时间和状态，`updateInfo()` 计算相对时间和 `NEW`。未提交的新增文章没有提交时间 |

`build_tree()` 根据可见文章构建目录并递归计算篇数。`blogTree`、`recentFiles` 和 `markdownCount` 通过 `catalog` 传给书房。修改文章时保留这个边界，避免把文章数据打包进场景模块。`updateTime` 是数据生成时间，线上构建时间来自首页的 `build-time` 元数据。

## 按功能定位代码

| 功能 | 文件和注意事项 |
|---|---|
| 页面入口与导航 | [App.tsx](src/App.tsx) 按需加载博客或贡献页。[blog-route.ts](src/lib/blog-route.ts) 处理 Hash、镜头参数与旧分类映射。分类改名时检查旧链接 |
| 快捷导航、画质、简洁博客 | [ImmersiveBlog.tsx](src/components/ImmersiveBlog.tsx) 管理界面、原生输入、快捷键、本地偏好与场景生命周期 |
| 三维书房 | [immersive-blog-scene.ts](src/lib/immersive-blog-scene.ts) 管理相机、灯光、书页、射线交互和资源释放。新增可点击物件使用 `interactive()`，外链集中在 [constants.ts](src/lib/constants.ts) |
| 配色和字体 | [index.css](src/index.css) 控制 HTML 界面，场景的 `PALETTE` 控制材质和部分文字颜色。贡献页有独立的 [contributions.css](src/components/contributions.css) |
| 搜索 | [blog-experience.ts](src/lib/blog-experience.ts) 负责索引、拼音、高亮、更新时间和本地存储。[SearchNotebook.tsx](src/components/SearchNotebook.tsx) 按需加载 [手账场景](src/lib/search-notebook-scene.ts) |
| 开源贡献 | [Contributions.tsx](src/components/Contributions.tsx) 展示已合并 PR。[contributions.ts](src/lib/contributions.ts) 校验快照并分组。[prepare-contributions.mjs](scripts/prepare-contributions.mjs) 判断是否到期，[sync-contributions.mjs](scripts/sync-contributions.mjs) 执行同步 |

## 加载和发布

- [vite.config.ts](vite.config.ts) 使用 `base: "./"`。普通构建使用本站脚本，GitHub Pages 使用 `cdn` 模式。保留贡献页直达时跳过书房预加载的行为。
- [scene-cdn.mjs](scripts/scene-cdn.mjs) 校验场景文件名与 SHA-384。匹配时预加载固定提交的 jsDelivr 文件，预加载超过 2.4 秒或失败时可回退本站。新构建与已发布文件不符时直接走本站。发布新场景的步骤见 [README](README.md#什么情况下要更新-jsdelivr)。
- [three-cdn.mjs](scripts/three-cdn.mjs) 从安装的 Three.js 包计算校验值，优先加载 UNPKG，超时为 3.2 秒。书房和搜索手账共用同一引擎。场景与引擎的回退不改变画质。
- [sw.js](public/sw.js) 仅复用当前作用域内带哈希的本站静态资源。HTML、外站脚本和贡献快照不在此缓存策略内。

## 验证

- 修改笔记或可见性时，重新生成数据，检查目录、文章链接、最近更新及无脚本目录。生成时间也会变化，提交前核对差异。
- 修改前端时运行 `pnpm test` 和 `pnpm build`。修改加载或缓存时另跑 `pnpm build --mode cdn` 和 `pnpm preview`，按 [回退验证步骤](README.md#验证回退和缓存) 检查实际请求。
- 修改场景时检查桌面与窄屏取景、书本点击、书页滚动、搜索和返回。比较截图时固定镜头、视口、设备像素比和画质。
