# Golemon Blogs 页面

[进入三维书房](https://golitter.github.io/glm-blogs/) · [翻阅目录](https://golitter.github.io/glm-blogs/directory.html) · [查看源码](../.github/blog-app/) · [本地运行与发布](../.github/blog-app/README.md)

Golemon Blogs 把这个仓库的 Markdown 笔记摆进了一间三维书房。左边的书架按主题找文章，右边的更新板看最近动过哪些笔记，桌上的搜索框适合找记得几个字的标题。选中文章后，浏览器会在新标签页打开 GitHub 上的原文。

这篇笔记以一篇文章从仓库到书架的过程为例，介绍页面的数据、交互和加载方式。

## 一篇笔记怎样上架

假设在 `llm/agent/` 下新增 `推理笔记.md`。重新生成数据后，它会依次出现在 `llm` 这本书、`agent` 子目录和搜索结果中。书名取自目录，文章标题取自文件名，正文留在 GitHub。即使文件里有一级标题，修改它也不会改变书页上的文章名。

### 数据流与内容可见性

[生成脚本](../.github/blog-app/scripts/generate-blog-data.py)从仓库根目录扫描 `*.md`，结合 Git 历史生成以下内容。

| 生成结果 | 页面如何使用 |
|---|---|
| `src/generated/blog-data.ts` | `blogTree` 保存目录、文件和递归篇数，`markdownCount` 是总篇数，`recentFiles` 用于更新板，`updateTime` 记录生成时间 |
| `public/directory.html` | 从同一棵目录树生成纯 HTML 文章链接，禁用 JavaScript 仍能阅读目录 |
| `public/contributions.json` | 复制已保存的开源贡献快照，供后续发布恢复数据 |

过滤路径时使用相对仓库根目录的路径，分隔符为 `/`。代码按以下顺序处理。

1. 忽略含 `dist` 路径段、任一路径段以点开头的文件，以及任意大小写的 `README.md`。因此这篇笔记会上架，前端目录里的说明文档不会。
2. `EXCLUDED_PATHS` 可以排除单个文件或整棵子目录。例如加入 `"notes/draft.md"` 只隐藏该文件，加入 `"tools/docker"` 会隐藏该目录的所有下级笔记。
3. `INCLUDE_ONLY` 限定某个目录内允许展示的完整文件路径。当前 `skills/` 仅收录 `skills/index.md`。已经排除的路径不能由这条规则重新加入。

通过过滤后，`CATEGORY_OVERRIDES` 决定是否改变展示位置。比如 [skills/index.md](../skills/index.md) 会摆在 `aicode` 书里，链接和搜索路径仍为 `skills/index.md`。这个例子也说明了为什么移书不一定要移动文件。

### 六个分类如何摆放

[书架布局函数](../.github/blog-app/src/lib/shelf-layout.ts)负责几何位置，[生成脚本](../.github/blog-app/scripts/generate-blog-data.py)中的 `CATEGORY_ORDER` 决定分类顺序。点击表中的书名可以直接进入对应分类。

| 层板 | 左 | 中 | 右 |
|---|---|---|---|
| 上层 | [aicode](https://golitter.github.io/glm-blogs/#/category/aicode) | [llm](https://golitter.github.io/glm-blogs/#/category/llm) | [ml](https://golitter.github.io/glm-blogs/#/category/ml) |
| 下层 | [backend](https://golitter.github.io/glm-blogs/#/category/backend) | [tools](https://golitter.github.io/glm-blogs/#/category/tools) | [notes](https://golitter.github.io/glm-blogs/#/category/notes) |

书架至少有两层，每层最多五本。布局先计算层数，再由总本数和层数计算每层容量。六本书排成两行，每行三本，最后一行单独居中。第十一个分类会让柜体增加一层，镜头随柜高调整。

没有可见文章的目录不会生成书本。新顶层目录排在指定分类之后，同组按名称排序。仓库根目录若有符合条件的散篇，会在末尾增加 `root` 分类。

### 为什么新文章没有出现在更新板

目录来自当前文件，更新板来自提交历史。脚本检查最近 40 条涉及 Markdown 的提交，过滤、去重并跳过已删除文件，最多取 5 篇。未提交的新文件可以在本地目录中看到，但没有对应的 Git 提交时间。

[更新标记](../.github/blog-app/src/lib/blog-experience.ts)取文章最近一次变更。只有状态为新增且距今不足 7 天才算 `NEW`。修改旧文章可以使它出现在更新板上，但不会因此得到新增标记。

## 页面和交互如何分工

[App.tsx](../.github/blog-app/src/App.tsx) 根据地址中的 Hash 按需加载书房或[开源贡献页](https://golitter.github.io/glm-blogs/#/contributions)。书房由两层组成。

- [React 界面](../.github/blog-app/src/components/ImmersiveBlog.tsx)负责快捷导航、首次引导、画质选择、原生搜索输入框和简洁目录。浏览器可以直接处理中文输入法、焦点和键盘操作。
- [Three.js 场景](../.github/blog-app/src/lib/immersive-blog-scene.ts)负责书本、更新板、灯光、相机和点击检测。`catalog` 从 React 传入，因此只更新文章时，浏览器可以继续复用场景脚本。

### 在书房中移动

在全景里拖动可以环绕观察，滚轮控制缩放。点击书本后，镜头移向书页。此时滚轮和拖动改为滚动文章列表，也支持方向键、`PageUp`、`PageDown`、`Home` 和 `End`。列表项进入可见范围时才创建内容，裁切边界也限制了可以点击的位置。按 `Esc` 或点击返回可以逐层退出。

点击桌上的小鸟会让它跳一下。顶部的「随便看看」会随机抽一篇文章并展示预览卡，点击「前往 GitHub 阅读」才打开原文。

### 搜索与分享

按 `Ctrl K` 或 `⌘ K` 打开搜索。试试输入 `llm agent`，两个词都要命中，顺序不限。[搜索逻辑](../.github/blog-app/src/lib/blog-experience.ts)匹配标题和路径，忽略大小写。拼音词典按需加载，在词典就绪前仍能用原文查找。要检索正文，请在 GitHub 仓库里搜索。

- 用 `↑`、`↓` 选中一项后按回车，直接打开文章。没有选中项时按回车，或点击「在书页中查看」，进入结果页。`Esc` 关闭搜索窗口。
- [搜索手账](../.github/blog-app/src/components/SearchNotebook.tsx)的 WebGL 封皮独立加载。模型创建失败时仍能使用原生表单。
- [路由模块](../.github/blog-app/src/lib/blog-route.ts)支持分享[分类](https://golitter.github.io/glm-blogs/#/category/llm/agent)、[最近更新](https://golitter.github.io/glm-blogs/#/recent)和[搜索结果](https://golitter.github.io/glm-blogs/#/search?q=codex)。`camera` 参数保存相机位置和观察目标共六个数。拖动结束后更新当前历史记录，浏览器后退仍能回到上一个页面。

六分类调整前的书签仍可用。`linux` 对应 `tools`，`others` 对应 `notes`，`good` 和 `skills` 对应 `aicode`，`research` 对应 `ml`，`wm` 对应 `ml/wm`。兼容逻辑只作用于分类路由。

## 画质和渲染节奏

[界面样式](../.github/blog-app/src/index.css)使用系统字体和蓝灰色导航。书架的胡桃木、松绿、藏蓝与金色材质在场景的 `PALETTE` 中定义。更换导航颜色与更换书本材质需要分别调整。

| 画质 | 像素比上限 | 活动帧率目标 | 主场景效果 |
|---|---:|---:|---|
| 高画质 | 1.7 | 60 fps | 抗锯齿、描边、阴影和 Bloom |
| 平衡 | 1.25 | 30 fps | 抗锯齿和描边 |
| 节能 | 1 | 30 fps | 直接绘制，关闭抗锯齿，减少几何分段 |

实际像素比取设备像素比与上限中的较小值。第一次访问时，视口宽度不超过 700 像素默认使用平衡模式，更宽的视口默认使用高画质。手动选择的档位会保存在本地。

启用环境动画时，静止约 1.8 秒后按约 12 fps 请求绘制，超过 30 秒后降到约 3 fps。节能模式或系统偏好减少动态效果时，静止后按需绘制。切到后台或打开搜索窗口时，已就绪的主场景暂停绘制。

## 首次打开时加载了什么

[发布构建](../.github/blog-app/vite.config.ts)在浏览器解析首页时就启动书房脚本的下载。React 挂载后请求场景，场景完成第一次绘制后通知 React 移除加载层。直接访问贡献页会跳过书房预加载。

| 资源 | 首选来源 | 遇到问题时 |
|---|---|---|
| React、书房界面、共享模块 | GitHub Pages | 页面模块加载失败时可点开纯 HTML 目录 |
| [书房场景](../.github/blog-app/scripts/scene-cdn.mjs) | jsDelivr 上固定提交的编译文件 | 下载超过 2.4 秒、校验或导入失败时，使用本站同一份场景 |
| [Three.js 核心与渲染模块](../.github/blog-app/scripts/three-cdn.mjs) | UNPKG 上的指定版本 | 加载超过 3.2 秒或出错时，使用本站同版本 Three.js |

两个 CDN 独立回退，画质档位保持不变。场景和 Three.js 文件都要通过 SHA-384 校验。浏览器会把场景依赖的共享模块和 Three.js 加载器解析回本站，避免在页面中创建两份引擎。这两个超时值只决定何时改走原站，不能用作整页首帧时间的上限。

如果 WebGL 初始化失败或上下文丢失，书房会切到 React 的「简洁博客」。加载期间也可以主动切换。完全禁用 JavaScript 时，直接使用[纯 HTML 目录](https://golitter.github.io/glm-blogs/directory.html)。

再次访问时，[Service Worker](../.github/blog-app/public/sw.js)可以复用浏览器已缓存的本站静态资源。首次访问要单独测量，从导航开始计时，直到三维画布出现、加载层消失后的第一个动画帧。只看加载提示出现的时间，会把真正的书房渲染漏掉。

构建命令、CDN 资源更新、缓存范围和回退验证见[前端维护指南](../.github/blog-app/README.md)。
