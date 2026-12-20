# Golemon Blogs 前端

[线上书房](https://golitter.github.io/glm-blogs/) · [无脚本目录](https://golitter.github.io/glm-blogs/directory.html) · [开源贡献](https://golitter.github.io/glm-blogs/#/contributions) · [页面设计与实现](../../notes/golemon-blogs页面.md)

本目录是 GitHub Pages 的前端工程。React 19 管理路由、导航和搜索表单，Three.js 绘制书房和书页。Vite 8、TypeScript 和 Tailwind CSS v4 负责构建。文章仍在仓库里维护，点击链接在 GitHub 阅读原文。

## 本地启动

准备 Git、Python 3、Node.js 和 pnpm。建议与 [工作流](../workflows/blog-page.yaml)保持一致，使用 Node.js 24 和 [package.json](package.json) 的 `packageManager` 指定的 pnpm 版本。生成目录需要 Git 历史，浅克隆可能缺少文章的更新时间。

从仓库根目录进入前端工程。下文所有命令均在 `.github/blog-app` 下执行。

```bash
cd .github/blog-app
pnpm install --frozen-lockfile
node scripts/generate-data.mjs
pnpm dev
```

打开终端给出的本地地址。开发服务器不会重新扫描 Markdown。新增、移动或删除文章后，另开终端在前端目录重跑 `node scripts/generate-data.mjs` 并刷新。该脚本会选择可用的 Python 命令，以 UTF-8 运行 [generate-blog-data.py](scripts/generate-blog-data.py)。

## 常见修改

| 想做什么 | 修改位置 |
|---|---|
| 收录文章、隐藏草稿、调整分类 | [生成脚本](scripts/generate-blog-data.py)中的 `EXCLUDED_PATHS`、`INCLUDE_ONLY`、`CATEGORY_ORDER`、`CATEGORY_OVERRIDES` |
| 改书架层数、间距和居中方式 | [shelf-layout.ts](src/lib/shelf-layout.ts) 与 [布局测试](scripts/shelf-layout.test.mjs) |
| 改镜头、书本、灯光、点击区域或书页 | [immersive-blog-scene.ts](src/lib/immersive-blog-scene.ts) |
| 改导航、表单、快捷键和简洁博客 | [ImmersiveBlog.tsx](src/components/ImmersiveBlog.tsx) 与 [index.css](src/index.css) |
| 改搜索匹配、拼音高亮或 `NEW` 标记 | [blog-experience.ts](src/lib/blog-experience.ts) |
| 改页面入口、分类路由和旧书签映射 | [App.tsx](src/App.tsx) 与 [blog-route.ts](src/lib/blog-route.ts) |
| 改搜索手账的外观 | [SearchNotebook.tsx](src/components/SearchNotebook.tsx) 与 [search-notebook-scene.ts](src/lib/search-notebook-scene.ts) |
| 改外链或开源贡献页 | [constants.ts](src/lib/constants.ts)、[Contributions.tsx](src/components/Contributions.tsx) 与 [contributions.css](src/components/contributions.css) |

当前书架上层为 `aicode / llm / ml`，下层为 `backend / tools / notes`。`skills/index.md` 归入 `aicode`，原始路径保留。收录示例、最近更新的判断规则和旧分类映射见[数据流与内容可见性](../../notes/golemon-blogs页面.md#数据流与内容可见性)。

`src/generated/blog-data.ts` 和 `public/directory.html` 由脚本生成。不要直接编辑生成文件。调整最近更新条数时，要同时修改生成脚本里的 `build_recent_files()` 和场景里的 `recentFiles.slice(0, 5)`。

## 测试与构建

```bash
pnpm test
pnpm build
pnpm preview
```

普通构建从本站加载全部页面脚本。要验证正式站点的 CDN 和回退路径，先停止上一次预览，再执行以下命令。

```bash
pnpm build --mode cdn
pnpm preview
```

两种构建都会通过 `prebuild` 重新生成数据，再运行 `tsc --noEmit` 和 Vite。后一次构建会替换本目录的 `dist/`。通过 `pnpm preview` 提供的 HTTP 地址查看结果，直接双击 `index.html` 无法验证模块加载与缓存。

### 发布前检查

1. 打开 `#/shelf`，检查六本书分两行居中。进入 `#/category/llm/agent`，滚动书页并按 `Esc` 返回。用 `#/category/wm` 检查旧链接能打开 `ml/wm`。
2. 用 `Ctrl K` 或 `⌘ K` 打开搜索，试用中文输入、拼音和方向键。打开最近更新中的一篇文章，核对它指向仓库中的实际文件。
3. 在新浏览器会话直接打开 `#/contributions`，确认没有下载书房场景或 Three.js。点击「返回博客」后检查三维画布和导航。
4. 测试「简洁博客」及 `directory.html`。后者应在禁用 JavaScript 后仍能显示完整目录。
5. 若改动加载逻辑，按下文分别检查正常、超时和原站回退。桌面和窄屏都要按原画质检查。

## 发布与资源加载

[Deploy Blog Page](../workflows/blog-page.yaml) 监听 `master` 和 `main` 上的 Markdown、前端工程及该工作流的变更。推送触发测试、类型检查、`vite build --mode cdn` 和 Pages 发布。针对这些分支的 PR 只做检查。发布目录为 `.github/blog-app/dist/`，构建时间由 `VITE_BUILD_TIME` 写入首页。

[构建配置](vite.config.ts)使用相对路径，支持 `/glm-blogs/` 子路径。直接访问书房时，浏览器预加载首屏模块。React、书房界面和共享模块来自本站，拼音词典、搜索手账与贡献页按需加载。

| 资源 | CDN 和校验 | 回退条件 |
|---|---|---|
| [书房场景](scripts/scene-cdn.mjs) | jsDelivr，固定 Git 提交和 SHA-384。导入映射把共享模块与 Three.js 加载器指回本站 | 不支持所需浏览器特性、预加载超过 2.4 秒、校验或导入失败时加载本站场景 |
| [Three.js](scripts/three-cdn.mjs) | UNPKG，版本与两个模块的 SHA-384 均从安装的 `three` 包取得 | 模块加载或导入超过 3.2 秒、校验或加载失败时使用本站同版本引擎 |

两个回退独立生效。画质选项与资源来源无关。WebGL 无法启动时，React 仍可显示简洁博客。

### 什么情况下要更新 jsDelivr

只改 Markdown 时，通常可以复用现有场景。构建会对比场景文件名和内容的 SHA-384。只要有一项不匹配，本次发布就直接预加载本站新文件，避免引用旧版脚本。要让新场景也走 CDN，按以下步骤发布。

1. 在目标源码版本执行 `pnpm build --mode cdn`。用下面的命令取得文件名和 SHA-384 校验值。

   ```bash
   node -e '
     const fs = require("node:fs")
     const { createHash } = require("node:crypto")
     const scenes = fs.readdirSync("dist/assets").filter(f => /^immersive-blog-scene-.*\.js$/.test(f))
     if (scenes.length !== 1) throw Error("请检查场景构建产物")
     const file = "assets/" + scenes[0]
     const bytes = fs.readFileSync("dist/" + file)
     console.log(file, "sha384-" + createHash("sha384").update(bytes).digest("base64"))
   '
   ```

2. 在[独立资源分支](https://github.com/golitter/glm-blogs/tree/codex/blog-scene-cdn)保留 `assets/` 目录结构，提交本次编译出的场景文件，更新 `NOTICE.txt` 中的来源、校验值和 Three.js 许可。该分支不触发 Pages 部署。
3. 使用资源分支的完整提交号和文件名拼出 `https://cdn.jsdelivr.net/gh/golitter/glm-blogs@<提交号>/assets/<文件名>`。下载后与本地构建逐字节核对。正常响应应允许跨域加载 JavaScript。
4. 在 [scene-cdn.mjs](scripts/scene-cdn.mjs) 更新 `commit`、`integrity` 和场景文件名。执行 `pnpm test` 和 `pnpm build --mode cdn`，确认 `dist/index.html` 包含新地址，并用 `pnpm preview` 验证后再发布主分支。

### 验证回退和缓存

- 在浏览器网络面板筛选 `immersive-blog-scene-`。正常情况下只有一份来自 jsDelivr 的场景请求。单独阻止 jsDelivr，刷新后应看到同名本站文件。再单独阻止 UNPKG，检查 `three.module-*.js`。同时阻止两者时，书架和搜索仍应可用。
- 比较画面时固定视口、设备像素比、画质和镜头。首次打开用全新浏览器配置，从导航开始计时，到 `.webgl-world canvas` 出现且 `.loading-screen` 消失后的首个动画帧。分别记录首帧、脚本耗时和回退次数，超时样本也计入结果。
- 生产构建在书房就绪后注册 [sw.js](public/sw.js)。它只对作用域内 `assets/` 下带八位内容哈希的 JS、CSS 和 WebP 的普通 GET 请求优先复用 HTTP 缓存。缓存返回 404 时重新请求。首页、带查询参数的文件、贡献快照、CDN 请求和强制刷新都不走这条逻辑。它不预缓存整个网站。
- 浏览器图标来自 `src/assets/blog-icon.webp`。替换原 PNG 后可运行 `cwebp -lossless -z 9 -exact -metadata all public/blog-icon.png -o src/assets/blog-icon.webp` 生成无损版本。

## 开源贡献

[贡献页](https://golitter.github.io/glm-blogs/#/contributions)按项目展示已合并的公开 PR。项目按 Stars 降序排列，每个项目内按合并时间倒序排列。项目默认展开，点击标题和 PR 链接可以前往 GitHub。

本地开发和普通构建读取 `src/generated/contributions.json`。需要主动更新时，使用已登录的 GitHub CLI 或环境变量 `GH_TOKEN`、`GITHUB_TOKEN`，在前端目录运行 `pnpm sync:contributions`。随后重新生成数据或构建，使 `public/contributions.json` 同步更新。

[同步脚本](scripts/sync-contributions.mjs)从 `PROFILE_URL` 读取账号，分页查找已合并的公开 PR，逐条核验并查询项目 Stars。[校验逻辑](src/lib/contributions.ts)检查账号、合并状态、时间、链接、去重与项目关联。分页期间总数变化或结果超过 1,000 条时会报错。全部通过后才替换快照，凭据不会进入页面。

[调度脚本](scripts/prepare-contributions.mjs)按北京时间计算距离上次已发布快照的自然日数。

| 触发方式 | 工作流行为 |
|---|---|
| 普通推送 | 恢复较新的线上快照，到期时同步，然后构建并发布 |
| 每天北京时间 09:17 的计划任务 | 满 5 个自然日才同步和发布，未到期则跳过 |
| 手动运行工作流 | 强制同步并发布 |
| PR 检查 | 使用仓库快照，只测试和构建 |

发布成功后，新的 `contributions.json` 随网站上线，无需自动创建 Git 提交。同步或部署失败不会推进线上快照日期。
