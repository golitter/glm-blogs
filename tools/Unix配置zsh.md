# Unix 配置 zsh：从安装到常用插件

> Codex(6.3 Astra)，人工审查

适用于 macOS、Ubuntu、Debian 和 Fedora。以下命令使用 Oh My Zsh 默认安装目录，已安装的组件可跳过。

## 1. 安装 zsh 和依赖

按系统选择一组命令。

```sh
# macOS 自带 zsh 和 curl，安装命令行工具获取 Git
xcode-select --install

# Ubuntu / Debian
sudo apt update
sudo apt install -y zsh git curl unzip less

# Fedora
sudo dnf install -y zsh git curl unzip less
```

确认安装成功。如果默认 Shell 已经是 zsh，跳过 `chsh`。

```sh
zsh --version
git --version
echo "$SHELL"
chsh -s "$(command -v zsh)"
```

更改默认 Shell 后重新登录生效。若 `chsh` 提示路径无效，用 `cat /etc/shells` 查看系统允许的 zsh 路径。

## 2. 安装 Oh My Zsh

先检查[安装脚本](https://github.com/ohmyzsh/ohmyzsh/blob/master/tools/install.sh)，按 `q` 退出 `less`。

```sh
curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh -o install-omz.sh
less install-omz.sh
```

确认后执行安装，保留已有的 `~/.zshrc`。

```sh
sh install-omz.sh --unattended --keep-zshrc
```

## 3. 安装插件

| 插件 | 用法 | 来源 |
| --- | --- | --- |
| `git` | `gst` 等同于 `git status` | 内置 |
| `z` | 访问过 `frontend` 后，用 `z front` 跳回该目录 | 内置 |
| `extract` | `extract demo.zip` 解压文件，依赖对应的解压工具 | 内置 |
| [zsh-autosuggestions](https://github.com/zsh-users/zsh-autosuggestions) | 根据历史命令给出建议，在行尾按 `→` 接受 | 另装 |
| [zsh-syntax-highlighting](https://github.com/zsh-users/zsh-syntax-highlighting) | 输入时高亮命令，方便发现拼写错误 | 另装 |

只需下载后两个插件。

```sh
plugins_dir="${ZSH_CUSTOM:-$HOME/.oh-my-zsh/custom}/plugins"
git clone --depth 1 https://github.com/zsh-users/zsh-autosuggestions.git "$plugins_dir/zsh-autosuggestions"
git clone --depth 1 https://github.com/zsh-users/zsh-syntax-highlighting.git "$plugins_dir/zsh-syntax-highlighting"
```

## 4. 配置 ~/.zshrc

编辑 `~/.zshrc`，把已有的 Oh My Zsh 配置替换为下面这段，保留自己的 `PATH`、别名等设置。语法高亮插件放在插件列表最后。

```zsh
export ZSH="$HOME/.oh-my-zsh"
ZSH_THEME="agnoster"

plugins=(
  git
  z
  extract
  zsh-autosuggestions
  zsh-syntax-highlighting
)

source "$ZSH/oh-my-zsh.sh"

# 可选：仅显示用户名，保留目录和 Git 分支
prompt_context() {
  prompt_segment "$AGNOSTER_CONTEXT_BG" "$AGNOSTER_CONTEXT_FG" "%n"
}
```

经常用 SSH 登录不同机器，建议删掉 `prompt_context` 函数，保留主题默认的主机名提示。

检查语法并启动 zsh。

```sh
zsh -n ~/.zshrc && exec zsh
```

执行 `type gst z extract` 检查内置插件。再运行一次 `echo hello`，重新输入 `echo h`，看是否出现历史建议。输入 `git` 和 `gitt` 对比高亮颜色。

## 5. 箭头和 Git 图标显示成方框

在**运行终端应用的电脑**上安装字体。通过 SSH 连接服务器时，字体装在本地。

- macOS 用 Homebrew 执行 `brew install --cask font-meslo-lg-nerd-font`。
- Linux 桌面从 [Nerd Fonts](https://www.nerdfonts.com/font-downloads) 下载 Meslo，解压后将 `.ttf` 文件放入 `~/.local/share/fonts/`，执行 `fc-cache -f`。

在终端的字体设置中选择 `MesloLGM Nerd Font`。VS Code 用户设置可添加 `"terminal.integrated.fontFamily": "MesloLGM Nerd Font"`。

重开终端，执行 `printf '\uE0B0  \uE0A0\n'`，应显示 `  `。

## 6. Conda 环境名重复

如果同时出现 `(base)` 和 `🐍 base`，在 `~/.zshrc` 末尾添加以下函数，再执行 `exec zsh`。

```zsh
prompt_virtualenv() { : }
```

这会关闭 agnoster 的虚拟环境提示，保留 Conda 自己的提示。Python venv 的主题提示也会一起关闭。
