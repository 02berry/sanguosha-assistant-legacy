"""生成包含全部玩法、首次自动准备运行文件的单个 Windows EXE。"""

import argparse
from hashlib import file_digest
import os
from pathlib import Path
from shutil import copy2
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from qibusha.__main__ import ROOT
from qibusha.catalog import load_recipes, read_json
from qibusha.diagnostics import HELP
from qibusha.embedded import PROJECTS
from qibusha.replay import load_locators
from tools.build_runtime import build


def freeze(project, entry, name, workspace, data, *, console):
    workspace.mkdir(parents=True, exist_ok=True)
    python = project / ".venv" / "Scripts" / "python.exe"
    check = subprocess.run([str(python), "-c", "import PyInstaller"], cwd=project, capture_output=True)
    if check.returncode:
        raise RuntimeError(f"{project.name} 的虚拟环境需要 PyInstaller 才能生成发布包")
    dist = workspace / "dist"
    command = [str(python), "-m", "PyInstaller", "--noconfirm", "--onedir", "--noupx",
               "--console" if console else "--windowed", "--name", name, "--paths", str(project),
               "--distpath", str(dist), "--workpath", str(workspace / "work"), "--specpath", str(workspace)]
    for path, destination in data:
        command.extend(("--add-data", f"{path}{os.pathsep}{destination}"))
    subprocess.run([*command, str(entry)], cwd=project, check=True)
    return dist / name


def freeze_launcher(bundle, work, output):
    # Windows 自带的 .NET Framework 编译器可把运行文件作为资源写入单个 EXE。
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    if not compiler.is_file():
        raise ValueError("未找到 Windows 的 .NET Framework C# 编译器")
    data = work / "assistant-payload.zip"
    with ZipFile(data, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for file in sorted(bundle.rglob("*")):
            if file.is_file():
                encoded = file.suffix.lower() in (".png", ".jpg", ".webp")
                archive.write(file, file.relative_to(bundle), compress_type=ZIP_STORED if encoded else ZIP_DEFLATED)
    with data.open("rb") as source:
        identifier = file_digest(source, "sha256").hexdigest()[:24]
    info = work / "BuildInfo.cs"
    info.write_text(f'internal static class BuildInfo {{ public const string Id = "{identifier}"; }}\n', encoding="ascii")
    program = work / "SanguoshaAssistant.exe"
    launcher = Path(__file__).with_name("assistant_launcher.cs")
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                    f"/out:{program}", f"/resource:{data},AssistantPayload", "/reference:System.IO.Compression.dll",
                    "/reference:System.IO.Compression.FileSystem.dll", str(launcher), str(info)], check=True)
    program.replace(output)


def release(output):
    output = output.resolve()
    if output.suffix.lower() != ".exe":
        raise ValueError("发布文件名必须以 .exe 结尾")
    output.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "test_temp").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="assistant-release-", dir=ROOT / "test_temp") as directory:
        work = Path(directory)
        stage = work / "payload"
        payload = work / "runtime.zip"
        build(payload)
        with ZipFile(payload) as archive:
            for item in archive.namelist():
                if item.startswith("data/"):
                    archive.extract(item, stage)
        data = stage / "data"
        shared = load_locators(read_json(data / "profile.json") | read_json(data / "entry_ui.json"), data)
        print(f"发布数据已实际载入 {len(load_recipes(data, shared))} 个关卡。", flush=True)
        entry = work / "launch_assistant.py"
        entry.write_text("from qibusha.assistant import main\nmain()\n", encoding="utf-8")
        bundle = freeze(ROOT, entry, "三国杀助手", work, [(stage / "data", "data")], console=False)
        entry = work / "component_entry.py"
        ui, worker = ROOT / "qibusha" / "module_ui.py", ROOT / "qibusha" / "module_worker.py"
        entry.write_text(
            "import sys\nimport module_ui\nimport module_worker\n"
            "intent = sys.argv.pop(1)\n"
            "raise SystemExit(module_ui.main() if intent == 'ui' else module_worker.main())\n",
            encoding="utf-8",
        )
        for source in ui, worker, ROOT / "qibusha" / "diagnostics.py":
            copy2(source, work / source.name)
        for mode, name in PROJECTS.items():
            project = ROOT.parent / name
            component = freeze(project, entry, "component", work / mode, [(project / "assets", "assets")],
                               console=True)
            target = bundle / "components" / mode
            target.parent.mkdir(exist_ok=True)
            component.rename(target)
        help_text = "\n\n".join(f"{code}  {title}\n{action}" for code, (title, action) in HELP.items())
        (bundle / "测试说明.txt").write_text(
            "双击发布的 EXE 即可启动助手，首次运行会自动准备运行文件。\n"
            "运行异常时，点击助手右上角「故障排查」，可以复制最近的错误详情。\n\n"
            + help_text + "\n", encoding="utf-8-sig")
        freeze_launcher(bundle, work, output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "三国杀助手.exe")
    release(parser.parse_args().output)


if __name__ == "__main__":
    main()
