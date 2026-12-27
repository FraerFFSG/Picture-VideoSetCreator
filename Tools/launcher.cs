using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

// Тонкий портативный лаунчер: запускает встроенный Python с App\main.py.
// Ничего не устанавливает и не пишет за пределы папки приложения.
internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string pythonw = Path.Combine(dir, "Runtime", "python", "pythonw.exe");
        string script = Path.Combine(dir, "App", "main.py");

        if (!File.Exists(pythonw) || !File.Exists(script))
        {
            MessageBox.Show(
                "Не найдены Runtime\\python\\pythonw.exe или App\\main.py.\n\n" +
                "Запускайте программу из папки, где лежат App и Runtime, " +
                "или установите её заново.",
                "PictureSetFinder",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return 1;
        }

        var command = new StringBuilder(Quote(script));
        foreach (string arg in args)
        {
            command.Append(' ').Append(Quote(arg));
        }

        var info = new ProcessStartInfo(pythonw, command.ToString())
        {
            WorkingDirectory = dir,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
#if PORTABLE
        // Сборка для релиза не должна подхватывать библиотеки другого Python.
        info.EnvironmentVariables.Remove("PYTHONPATH");
        info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
#endif

        try
        {
            Process.Start(info);
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "Не удалось запустить приложение:\n" + ex.Message,
                "PictureSetFinder",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }

    private static string Quote(string value)
    {
        return "\"" + value.Replace("\"", "\\\"") + "\"";
    }
}
