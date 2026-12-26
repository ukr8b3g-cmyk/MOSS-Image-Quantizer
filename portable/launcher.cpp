#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <string>

// Keep the launch drive even when it is a second mount point or a SUBST alias.
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    wchar_t path[32768];
    DWORD n = GetModuleFileNameW(nullptr, path, ARRAYSIZE(path));
    if (!n || n == ARRAYSIZE(path)) return 1;
    std::wstring root(path, n);
    root.resize(root.rfind(L'\\'));
    auto python = root + L"\\runtime\\python.exe";
    auto app = root + L"\\app\\app.py";
    auto command = L"\"" + python + L"\" -X utf8 -B -s \"" + app + L"\"";
    int count = 0;
    auto args = CommandLineToArgvW(GetCommandLineW(), &count);
    if (args && count == 2 && GetFileAttributesW(args[1]) != INVALID_FILE_ATTRIBUTES) {
        command += L" --file \"" + std::wstring(args[1]) + L"\"";
    }
    if (args) LocalFree(args);
    STARTUPINFOW si{sizeof(si)};
    PROCESS_INFORMATION proc{};
    if (GetFileAttributesW(app.c_str()) == INVALID_FILE_ATTRIBUTES ||
        !CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, root.c_str(), &si, &proc)) {
        MessageBoxW(nullptr, L"Extract the entire ZIP and keep app and runtime beside the launcher.\n"
           L"ZIP 全体を展開し、app と runtime を起動ファイルの隣に置いてください。",
           L"MOSS Image Quantizer Portable", MB_ICONERROR);
        return 1;
    }
    CloseHandle(proc.hThread);
    WaitForSingleObject(proc.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(proc.hProcess, &code);
    CloseHandle(proc.hProcess);
    if (code) MessageBoxW(nullptr, L"Check write access and run Launch.cmd for details.\n"
        L"書き込み権限を確認し、Launch.cmd で詳細を確認してください。",
        L"MOSS Image Quantizer Portable", MB_ICONERROR);
    return int(code);
}
