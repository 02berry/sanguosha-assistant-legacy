// 从单个 EXE 启动助手，首次运行解包到当前用户的本地目录。
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class Launcher
{
    private const string Title = "三国杀助手";

    [STAThread]
    private static int Main()
    {
        Application.EnableVisualStyles();
        bool first;
        using (var instance = new Mutex(true, @"Local\SanguoshaAssistant-02berry", out first))
        {
            if (!first)
                return 0;

            try
            {
                string packages = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "SanguoshaAssistant", "packages");
                string directory = Path.Combine(packages, BuildInfo.Id);
                string executable = Path.Combine(directory, Title + ".exe");
                if (!File.Exists(executable))
                    UnpackWithProgress(directory);

                using (var app = Process.Start(new ProcessStartInfo(executable) {
                    WorkingDirectory = directory, UseShellExecute = false
                }))
                    app.WaitForExit();
                return 0;
            }
            catch (Exception error)
            {
                MessageBox.Show("[SGS-402] 启动准备失败。请检查当前用户的磁盘空间及文件访问权限。\n\n"
                    + error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            finally
            {
                instance.ReleaseMutex();
            }
        }
    }

    private static void UnpackWithProgress(string directory)
    {
        Exception failure = null;
        using (var form = new Form {
            Text = Title, ClientSize = new Size(365, 91), StartPosition = FormStartPosition.CenterScreen,
            FormBorderStyle = FormBorderStyle.FixedDialog, ControlBox = false, ShowInTaskbar = true
        })
        {
            form.Controls.Add(new Label { Text = "正在准备首次启动，请稍候…", AutoSize = true, Location = new Point(17, 15) });
            form.Controls.Add(new ProgressBar { Style = ProgressBarStyle.Marquee, Location = new Point(17, 47), Width = 330 });
            form.Shown += async (sender, args) => {
                try { await Task.Run(() => Unpack(directory)); }
                catch (Exception error) { failure = error; }
                finally { form.Close(); }
            };
            form.ShowDialog();
        }
        if (failure != null)
            throw new IOException(failure.Message, failure);
    }

    private static void Unpack(string directory)
    {
        string staging = directory + "." + Guid.NewGuid().ToString("N") + ".tmp";
        Directory.CreateDirectory(staging);
        try
        {
            using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("AssistantPayload"))
            using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
                archive.ExtractToDirectory(staging);

            if (!File.Exists(Path.Combine(staging, Title + ".exe")))
                throw new IOException("发布文件缺少助手主程序。");
            if (Directory.Exists(directory))
                Directory.Move(directory, directory + "." + Guid.NewGuid().ToString("N") + ".invalid");
            Directory.Move(staging, directory);
        }
        finally
        {
            if (Directory.Exists(staging))
                Directory.Delete(staging, true);
        }
    }
}
