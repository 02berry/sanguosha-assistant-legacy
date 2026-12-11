# 三国杀助手

Windows 桌面助手，提供日常、钓鱼、七步杀和屯田四个玩法页签。四个页签共用模拟器和客户端选择，支持雷电、MuMu，以及三国杀移动版的官方、OPPO 和九游渠道。

## 使用

从 [GitHub Releases](https://github.com/02berry/sanguosha-assistant/releases) 下载 `SanguoshaAssistant.exe` 后双击。首次打开会自动准备运行文件，随后进入助手。雷电和 MuMu 同时运行时，在助手顶部手动选择本次要用的模拟器和客户端。

## 源码与构建

- `sgs_qibusha` 提供统一窗口、设备连接、日常与七步杀。
- `achao_fishing` 提供钓鱼界面、画面识别和运行逻辑。
- `sgs_tuntian` 提供屯田界面、画面识别和运行逻辑。

需要 Windows x64、Python 3.12、.NET Framework 和相应模拟器。三个项目分别使用自己的虚拟环境，以便保留各自的视觉识别依赖。在仓库根目录执行以下 PowerShell 命令。

```powershell
py -3.12 -m venv sgs_qibusha\.venv
py -3.12 -m venv achao_fishing\.venv
py -3.12 -m venv sgs_tuntian\.venv
sgs_qibusha\.venv\Scripts\python.exe -m pip install -r sgs_qibusha\requirements.txt pyinstaller==6.22.3
achao_fishing\.venv\Scripts\python.exe -m pip install -r achao_fishing\requirements.txt
sgs_tuntian\.venv\Scripts\python.exe -m pip install -r sgs_tuntian\requirements-build.txt
Set-Location sgs_qibusha
.\.venv\Scripts\python.exe -m qibusha.assistant
```

在 `sgs_qibusha` 目录生成单文件发布程序。

```powershell
.\.venv\Scripts\python.exe -m tools.build_assistant --output dist\SanguoshaAssistant.exe
```

账号体检档案、鱼获统计和运行日志保存在当前用户的本机应用数据目录。

各模块可运行 `.venv\Scripts\python.exe -m unittest discover -s tests -q`。依赖本机历史实拍的测试，在只有源码的检出中自动跳过。

## 首次公开版本

这里留存 02berry 于 2026-12-05 发布的 `v0.1.0-beta.1`，对应原工程提交 `6916c29f8929f7b597111f732ccf4b7093610afa`。

本版由 02berry 编写且有权许可的源码采用 MIT 许可。转载、修改或再分发时，请随代码保留版权声明和许可全文。第三方组件及游戏素材继续适用各自的许可或权利归属。请勿误署为其他原作者。首版程序见本仓 Releases。
