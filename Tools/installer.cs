using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

// Установщик: распаковывает приложение с собственным Python и докачивает
// библиотеки, ffmpeg и модели с официальных сайтов. Прав администратора не требует.
// Тихий режим: Setup.exe /S [/CPU] [/NOMODELS] [/NOSHORTCUT] /D=C:\папка
internal sealed class Options
{
    public string Folder;
    public bool Gpu;
    public bool Models = true;
    public bool Shortcut = true;
}

internal sealed class Installer
{
    public const string AppName = "Picture-VideoSetCreator";
    public const string LauncherName = AppName + ".exe";
    private const string Marker = "installed.txt";
    private const string FfmpegUrl = "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip";
    private const string FfmpegHash = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd";

    private readonly Options options;
    private readonly Action<string> step;
    private readonly Action<int> percent;
    private readonly Action<string> log;
    private volatile bool cancelled;
    private Process child;
    private readonly object gate = new object();

    public string Warning = "";

    public Installer(Options options, Action<string> step, Action<int> percent, Action<string> log)
    {
        this.options = options;
        this.step = step;
        this.percent = percent;
        this.log = log;
    }

    public static string DefaultFolder()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), AppName);
    }

    public static bool HasNvidia()
    {
        return File.Exists(Path.Combine(Environment.SystemDirectory, "nvcuda.dll"));
    }

    public static string CheckFolder(Options o)
    {
        string full;
        try { full = Path.GetFullPath(o.Folder); }
        catch (Exception) { return "Укажите папку полностью, например C:\\" + AppName + "."; }
        if (full.Length > 90) return "Путь слишком длинный. Выберите папку ближе к корню диска.";
        if (Path.GetPathRoot(full).TrimEnd('\\') == full.TrimEnd('\\')) return "Нельзя ставить в корень диска. Укажите отдельную папку.";
        if (Directory.Exists(full) && Directory.EnumerateFileSystemEntries(full).Any() && !File.Exists(Path.Combine(full, Marker)))
            return "В этой папке уже есть другие файлы. Выберите пустую или новую папку.";
        try
        {
            var drive = new DriveInfo(Path.GetPathRoot(full));
            long need = (o.Gpu ? 14L : 9L) << 30;
            if (!File.Exists(Path.Combine(full, Marker)) && drive.AvailableFreeSpace < need)
                return "На диске нужно не меньше " + (need >> 30) + " ГБ свободного места.";
        }
        catch (Exception) { }
        o.Folder = full;
        return null;
    }

    public void Cancel()
    {
        cancelled = true;
        lock (gate)
        {
            if (child == null) return;
            try
            {
                Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + child.Id) { CreateNoWindow = true, UseShellExecute = false }).WaitForExit(5000);
            }
            catch (Exception) { }
        }
    }

    private void Check()
    {
        if (cancelled) throw new OperationCanceledException();
    }

    public void Run()
    {
        ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;
        string root = options.Folder;
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, Marker), AppName + " " + Assembly.GetExecutingAssembly().GetName().Version, Encoding.UTF8);
        string python = Path.Combine(root, "Runtime", "python", "python.exe");
        string lists = Path.Combine(root, "Tools");

        step("Шаг 1 из 5. Распаковываю приложение");
        Unpack(root);

        step("Шаг 2 из 5. Скачиваю библиотеки");
        const string pip = "-s -m pip install --no-input --no-cache-dir --disable-pip-version-check --progress-bar raw --no-warn-script-location --no-deps --only-binary=:all: ";
        Execute(python, pip + "-r " + Quote(Path.Combine(lists, "requirements-lock.txt")) + " --index-url https://pypi.org/simple", root);

        step("Шаг 3 из 5. Скачиваю PyTorch " + (options.Gpu ? "для NVIDIA (около 2,5 ГБ)" : "для процессора"));
        string flavour = options.Gpu ? "cu126" : "cpu";
        Execute(python, pip + "torch==2.14.1+" + flavour + " --index-url https://download.pytorch.org/whl/" + flavour, root);
        CopyRuntime(root);

        step("Шаг 4 из 5. Скачиваю ffmpeg для видео");
        Ffmpeg(root);

        if (options.Models)
        {
            step("Шаг 5 из 5. Скачиваю модели (около 5 ГБ)");
            try { Execute(python, "-s " + Quote(Path.Combine(root, "App", "main.py")) + " --download-models", root); }
            catch (InvalidOperationException)
            {
                Check();
                Warning = "Не все модели скачались. Приложение предложит докачать их при запуске.";
                log(Warning);
            }
        }

        step("Проверяю установку");
        Execute(python, "-s -c \"import sys;sys.path.insert(0,'App');import torch,transformers,scipy,sentencepiece,PySide6.QtMultimediaWidgets,ui.main_window;print('torch',torch.__version__,'cuda',torch.cuda.is_available())\"", root);
        if (options.Shortcut) Shortcuts(root);
        percent(100);
        step("Готово");
    }

    private void Unpack(string root)
    {
        string prefix = root.TrimEnd('\\') + "\\";
        string app = Path.Combine(root, "App");
        if (Directory.Exists(app)) Directory.Delete(app, true);
        using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
        using (var zip = new ZipArchive(stream, ZipArchiveMode.Read))
        {
            int done = 0;
            foreach (ZipArchiveEntry entry in zip.Entries)
            {
                Check();
                string target = Path.GetFullPath(Path.Combine(root, entry.FullName));
                if (!target.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) throw new IOException("Неверный путь в архиве.");
                Directory.CreateDirectory(Path.GetDirectoryName(target));
                entry.ExtractToFile(target, true);
                percent(++done * 100 / zip.Entries.Count);
            }
        }
    }

    // На чистой Windows может не быть библиотек Visual C++: берём копию из Qt.
    private static void CopyRuntime(string root)
    {
        string python = Path.Combine(root, "Runtime", "python");
        string qt = Path.Combine(python, "Lib", "site-packages", "PySide6");
        foreach (string name in new[] { "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcomp140.dll" })
        {
            string source = Path.Combine(qt, name), target = Path.Combine(python, name);
            if (File.Exists(source) && !File.Exists(target)) File.Copy(source, target);
        }
    }

    private void Ffmpeg(string root)
    {
        string folder = Path.Combine(root, "Runtime", "ffmpeg");
        if (File.Exists(Path.Combine(folder, "ffmpeg.exe")) && File.Exists(Path.Combine(folder, "ffprobe.exe"))) return;
        Directory.CreateDirectory(folder);
        string part = Path.Combine(folder, "ffmpeg.zip.part");
        try
        {
            var request = (HttpWebRequest)WebRequest.Create(FfmpegUrl);
            request.UserAgent = AppName;
            using (var hash = SHA256.Create())
            {
                using (WebResponse response = request.GetResponse())
                using (Stream input = response.GetResponseStream())
                using (FileStream output = File.Create(part))
                {
                    long total = response.ContentLength, got = 0;
                    var buffer = new byte[1 << 17];
                    int read;
                    while ((read = input.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        Check();
                        output.Write(buffer, 0, read);
                        hash.TransformBlock(buffer, 0, read, null, 0);
                        got += read;
                        if (total > 0) percent((int)(got * 100 / total));
                    }
                    hash.TransformFinalBlock(buffer, 0, 0);
                }
                string actual = BitConverter.ToString(hash.Hash).Replace("-", "").ToLowerInvariant();
                if (actual != FfmpegHash) throw new IOException("Контрольная сумма ffmpeg не совпала, файл не использован.");
            }
            using (ZipArchive zip = ZipFile.OpenRead(part))
                foreach (ZipArchiveEntry entry in zip.Entries)
                    if (entry.Name == "ffmpeg.exe" || entry.Name == "ffprobe.exe" || entry.Name == "LICENSE")
                        entry.ExtractToFile(Path.Combine(folder, entry.Name), true);
        }
        finally { File.Delete(part); }
    }

    private void Execute(string file, string arguments, string root)
    {
        Check();
        percent(-1);
        string temp = Path.Combine(root, "setup-temp");
        Directory.CreateDirectory(temp);
        var info = new ProcessStartInfo(file, arguments)
        {
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        foreach (string name in new[] { "PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE" })
            info.EnvironmentVariables.Remove(name);
        info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        info.EnvironmentVariables["PYTHONUTF8"] = "1";
        info.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
        info.EnvironmentVariables["PIP_CONFIG_FILE"] = "nul";
        info.EnvironmentVariables["TEMP"] = temp;
        info.EnvironmentVariables["TMP"] = temp;
        var tail = new Queue<string>();
        DataReceivedEventHandler read = (sender, e) =>
        {
            if (string.IsNullOrWhiteSpace(e.Data)) return;
            Match match = Regex.Match(e.Data, @"^Progress (\d+) of (\d+)");
            if (match.Success)
            {
                double total = double.Parse(match.Groups[2].Value);
                if (total > 0) percent((int)(double.Parse(match.Groups[1].Value) * 100 / total));
                return;
            }
            match = Regex.Match(e.Data, @"(\d{1,3})%\|");
            if (match.Success) { percent(Math.Min(100, int.Parse(match.Groups[1].Value))); return; }
            if (Regex.IsMatch(e.Data, @"^\d{4}-\d\d-\d\d \S+ (DEBUG|INFO) ")) return;
            lock (tail) { tail.Enqueue(e.Data); if (tail.Count > 12) tail.Dequeue(); }
            log(e.Data);
        };
        int code;
        using (var process = new Process { StartInfo = info })
        {
            process.OutputDataReceived += read;
            process.ErrorDataReceived += read;
            lock (gate) { process.Start(); child = process; }
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            process.WaitForExit();
            code = process.ExitCode;
            lock (gate) child = null;
        }
        try { Directory.Delete(temp, true); } catch (Exception) { }
        Check();
        if (code != 0) lock (tail) throw new InvalidOperationException(string.Join(Environment.NewLine, tail));
    }

    private static void Shortcuts(string root)
    {
        Type type = Type.GetTypeFromProgID("WScript.Shell");
        if (type == null) return;
        dynamic shell = Activator.CreateInstance(type);
        foreach (Environment.SpecialFolder place in new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs })
        {
            dynamic link = shell.CreateShortcut(Path.Combine(Environment.GetFolderPath(place), AppName + ".lnk"));
            link.TargetPath = Path.Combine(root, LauncherName);
            link.WorkingDirectory = root;
            link.Save();
        }
    }

    private static string Quote(string value) { return "\"" + value.TrimEnd('\\') + "\""; }
}

internal sealed class MainForm : Form
{
    private readonly TextBox folder = new TextBox();
    private readonly Button browse = new Button();
    private readonly RadioButton gpu = new RadioButton(), cpu = new RadioButton();
    private readonly CheckBox models = new CheckBox(), shortcut = new CheckBox();
    private readonly Button start = new Button(), close = new Button();
    private readonly Label step = new Label();
    private readonly ProgressBar bar = new ProgressBar();
    private readonly TextBox output = new TextBox();
    private Installer installer;
    private bool finished;

    public MainForm()
    {
        SuspendLayout();
        AutoScaleDimensions = new SizeF(96F, 96F);
        AutoScaleMode = AutoScaleMode.Dpi;
        Text = "Установка " + Installer.AppName;
        Font = new Font("Segoe UI", 10F);
        BackColor = Color.FromArgb(20, 28, 51);
        ForeColor = Color.FromArgb(238, 242, 252);
        ClientSize = new Size(640, 520);
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch (Exception) { }

        AddLabel("Собирает фото и видео в сеты", 24, 18, 590, 34, 16F, false);
        AddLabel("Приложение, Python и всё остальное ставится в одну папку. Права администратора не нужны.", 24, 54, 590, 24, 9.5F, true);
        AddLabel("Папка установки", 24, 92, 300, 22, 10F, false);
        folder.SetBounds(24, 116, 476, 28);
        folder.Text = Installer.DefaultFolder();
        folder.BackColor = Color.FromArgb(30, 41, 71);
        folder.ForeColor = ForeColor;
        folder.BorderStyle = BorderStyle.FixedSingle;
        Style(browse, "Выбрать…", 510, 114, 106, 30, false);
        browse.Click += (s, e) =>
        {
            using (var dialog = new FolderBrowserDialog())
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    folder.Text = Path.Combine(dialog.SelectedPath, Installer.AppName);
        };
        bool nvidia = Installer.HasNvidia();
        Option(gpu, "Видеокарта NVIDIA: быстро, около 10 ГБ на диске", 24, 160);
        Option(cpu, "Только процессор: в 5–8 раз медленнее, около 7 ГБ", 24, 186);
        gpu.Checked = nvidia;
        cpu.Checked = !nvidia;
        Option(models, "Сразу скачать модели распознавания (около 5 ГБ)", 24, 220);
        Option(shortcut, "Ярлыки на рабочем столе и в меню «Пуск»", 24, 246);
        models.Checked = shortcut.Checked = true;

        step.SetBounds(24, 286, 592, 24);
        step.Text = "Нужен интернет. При 100 Мбит/с установка займёт примерно 20 минут.";
        bar.SetBounds(24, 314, 592, 16);
        output.SetBounds(24, 342, 592, 112);
        output.Multiline = true;
        output.ReadOnly = true;
        output.ScrollBars = ScrollBars.Vertical;
        output.BackColor = Color.FromArgb(13, 20, 38);
        output.ForeColor = Color.FromArgb(179, 191, 219);
        output.BorderStyle = BorderStyle.None;
        output.Font = new Font("Consolas", 9F);
        output.AccessibleName = "Ход установки";
        Style(start, "Установить", 400, 470, 116, 34, true);
        Style(close, "Закрыть", 526, 470, 90, 34, false);
        start.Click += (s, e) => { if (finished) Launch(); else Begin(); };
        close.Click += (s, e) => Close();
        Controls.AddRange(new Control[] { folder, browse, gpu, cpu, models, shortcut, step, bar, output, start, close });
        AcceptButton = start;
        ResumeLayout(false);
    }

    private void AddLabel(string text, int x, int y, int w, int h, float size, bool soft)
    {
        var label = new Label { Text = text, Font = new Font("Segoe UI", size) };
        label.SetBounds(x, y, w, h);
        if (soft) label.ForeColor = Color.FromArgb(179, 191, 219);
        Controls.Add(label);
    }

    private static void Option(ButtonBase control, string text, int x, int y)
    {
        control.Text = text;
        control.SetBounds(x, y, 592, 24);
    }

    private static void Style(Button button, string text, int x, int y, int w, int h, bool main)
    {
        button.Text = text;
        button.SetBounds(x, y, w, h);
        button.FlatStyle = FlatStyle.Flat;
        button.FlatAppearance.BorderSize = 0;
        button.BackColor = main ? Color.FromArgb(65, 89, 224) : Color.FromArgb(44, 57, 94);
        button.ForeColor = Color.White;
    }

    private void Ui(Action action)
    {
        try { if (IsHandleCreated && !IsDisposed) BeginInvoke(action); } catch (InvalidOperationException) { }
    }

    private void Percent(int value)
    {
        Ui(() =>
        {
            bar.Style = value < 0 ? ProgressBarStyle.Marquee : ProgressBarStyle.Continuous;
            if (value >= 0) bar.Value = Math.Min(100, value);
        });
    }

    private void Lock(bool busy)
    {
        foreach (Control c in new Control[] { folder, browse, gpu, cpu, models, shortcut, start }) c.Enabled = !busy;
        close.Text = busy ? "Отмена" : "Закрыть";
    }

    private void Begin()
    {
        var options = new Options { Folder = folder.Text.Trim(), Gpu = gpu.Checked, Models = models.Checked, Shortcut = shortcut.Checked };
        string problem = Installer.CheckFolder(options);
        if (problem != null)
        {
            MessageBox.Show(this, problem, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        folder.Text = options.Folder;
        output.Clear();
        Lock(true);
        installer = new Installer(options, t => Ui(() => step.Text = t), Percent, t => Ui(() => output.AppendText(t + Environment.NewLine)));
        new Thread(() =>
        {
            string message = null;
            bool cancelled = false;
            try { installer.Run(); }
            catch (OperationCanceledException) { cancelled = true; }
            catch (Exception ex) { message = ex.Message; }
            Ui(() => Finish(message, cancelled));
        }) { IsBackground = true }.Start();
    }

    private void Finish(string message, bool cancelled)
    {
        string warning = installer.Warning;
        installer = null;
        Lock(false);
        bar.Style = ProgressBarStyle.Continuous;
        if (cancelled) { bar.Value = 0; step.Text = "Установка отменена. Нажмите «Установить», чтобы продолжить."; return; }
        if (message != null)
        {
            bar.Value = 0;
            step.Text = "Установка не завершена. Проверьте интернет и нажмите «Установить» ещё раз.";
            output.AppendText(Environment.NewLine + message + Environment.NewLine);
            return;
        }
        finished = true;
        start.Text = "Запустить";
        step.Text = warning.Length > 0 ? warning : "Готово. Приложение установлено.";
    }

    private void Launch()
    {
        Process.Start(new ProcessStartInfo(Path.Combine(folder.Text, Installer.LauncherName)) { WorkingDirectory = folder.Text, UseShellExecute = true });
        Close();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (installer != null)
        {
            e.Cancel = true;
            if (MessageBox.Show(this, "Прервать установку? Её можно будет продолжить позже.", Text, MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes)
            {
                Installer current = installer;
                if (current != null) new Thread(current.Cancel) { IsBackground = true }.Start();
            }
        }
        base.OnFormClosing(e);
    }
}

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Any(a => a.Equals("/S", StringComparison.OrdinalIgnoreCase))) return Silent(args);
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new MainForm());
        return 0;
    }

    private static int Silent(string[] args)
    {
        Func<string, bool> has = name => args.Any(a => a.Equals(name, StringComparison.OrdinalIgnoreCase));
        string target = args.FirstOrDefault(a => a.StartsWith("/D=", StringComparison.OrdinalIgnoreCase));
        var options = new Options
        {
            Folder = target == null ? Installer.DefaultFolder() : target.Substring(3),
            Gpu = !has("/CPU") && Installer.HasNvidia(),
            Models = !has("/NOMODELS"),
            Shortcut = !has("/NOSHORTCUT"),
        };
        if (Installer.CheckFolder(options) != null) return 2;
        Directory.CreateDirectory(options.Folder);
        using (var writer = new StreamWriter(Path.Combine(options.Folder, "setup.log"), false, Encoding.UTF8) { AutoFlush = true })
        {
            Action<string> write = text => { lock (writer) writer.WriteLine(DateTime.Now.ToString("HH:mm:ss ") + text); };
            // setup.log появляется раньше метки установки, поэтому проверка папки уже пройдена.
            try { new Installer(options, write, p => { }, write).Run(); return 0; }
            catch (Exception ex) { write("ОШИБКА: " + ex.Message); return 1; }
        }
    }
}
