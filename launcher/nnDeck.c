/* nnDeck.exe: what the user double-clicks on Windows.
 *
 * First start: shows a small window while uv (bin\uv.exe) sets up Python and the few packages
 * the interface needs, all inside this folder. Later starts go straight to the program.
 * No console window appears; everything uv prints is kept in userdata\setup_log.txt.
 *
 * nnDeck.exe --details keeps a console open for people who want to watch.
 *
 * Build: see build.py. Plain Win32, no other libraries.
 */
#ifndef UNICODE
#define UNICODE
#endif
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>

#ifndef ND_VERSION
#define ND_VERSION L"0.0.0"
#endif
#define PATH_MAX_ 32768
#define WM_FAILED (WM_APP + 1)
#define WM_READY (WM_APP + 2)
#define WM_STEP (WM_APP + 3)

enum { T_TITLE, T_STEP1, T_STEP2, T_WAIT, T_FAIL, T_NO_UV, T_WRITE, T_COUNT };
static const wchar_t *TEXTS[3][T_COUNT] = {
    {L"nnDeck", L"Setting up Python (1/2)", L"Setting up the interface (2/2)",
     L"Only needed the first time. It takes a few minutes and needs an internet connection.",
     L"nnDeck could not be set up.\n\nPlease check the internet connection and start nnDeck again. Details are in:\n",
     L"The file bin\\uv.exe is missing. Please unpack the complete nnDeck zip file and start nnDeck from the unpacked folder.",
     L"nnDeck cannot write to its own folder. Please move the nnDeck folder somewhere else, for example to drive D or your Documents."},
    {L"nnDeck", L"正在準備 Python（1／2）", L"正在準備介面（2／2）",
     L"只有第一次需要，大約幾分鐘，請保持網路連線。",
     L"nnDeck 沒有準備完成。\n\n請確認網路連線，再重新開啟 nnDeck。詳細紀錄在：\n",
     L"找不到 bin\\uv.exe。請把 nnDeck 的 zip 完整解壓縮，再從解壓縮後的資料夾開啟。",
     L"nnDeck 無法在自己的資料夾裡寫入檔案。請把整個 nnDeck 資料夾移到別的位置，例如 D 槽或「文件」。"},
    {L"nnDeck", L"正在准备 Python（1／2）", L"正在准备界面（2／2）",
     L"只有第一次需要，大约几分钟，请保持网络连接。",
     L"nnDeck 没有准备完成。\n\n请确认网络连接，再重新打开 nnDeck。详细记录在：\n",
     L"找不到 bin\\uv.exe。请把 nnDeck 的 zip 完整解压缩，再从解压缩后的文件夹打开。",
     L"nnDeck 无法在自己的文件夹里写入文件。请把整个 nnDeck 文件夹移到别的位置，例如 D 盘或“文档”。"}};

static const wchar_t **T;
static wchar_t root[PATH_MAX_], logfile[PATH_MAX_];
static HWND label;
static BOOL details;

static void pick_language(void) {
    LANGID id = GetUserDefaultUILanguage();
    int i = 0;
    if (PRIMARYLANGID(id) == LANG_CHINESE)
        i = (SUBLANGID(id) == SUBLANG_CHINESE_SIMPLIFIED || SUBLANGID(id) == SUBLANG_CHINESE_SINGAPORE) ? 2 : 1;
    T = TEXTS[i];
}

static wchar_t *join(const wchar_t *tail) {
    size_t n = wcslen(root) + wcslen(tail) + 2;
    wchar_t *p = malloc(n * sizeof(wchar_t));
    swprintf(p, n, L"%ls\\%ls", root, tail);
    return p;
}

static BOOL exists(const wchar_t *tail) {
    wchar_t *p = join(tail);
    BOOL yes = GetFileAttributesW(p) != INVALID_FILE_ATTRIBUTES;
    free(p);
    return yes;
}

/* userdata\app_ready.txt holds the version the environment was made for. */
static BOOL ready(void) {
    if (!exists(L"userdata\\app\\Scripts\\pythonw.exe")) return FALSE;
    wchar_t *p = join(L"userdata\\app_ready.txt");
    HANDLE f = CreateFileW(p, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    free(p);
    if (f == INVALID_HANDLE_VALUE) return FALSE;
    wchar_t text[64] = {0};
    DWORD got = 0;
    ReadFile(f, text, sizeof(text) - sizeof(wchar_t), &got, NULL);
    CloseHandle(f);
    return wcscmp(text, ND_VERSION) == 0;
}

static BOOL mark_ready(void) {
    wchar_t *p = join(L"userdata\\app_ready.txt");
    HANDLE f = CreateFileW(p, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    free(p);
    if (f == INVALID_HANDLE_VALUE) return FALSE;
    DWORD put;
    BOOL ok = WriteFile(f, ND_VERSION, (DWORD)(wcslen(ND_VERSION) * sizeof(wchar_t)), &put, NULL);
    CloseHandle(f);
    return ok;
}

/* Runs a program in the nnDeck folder. wait: until it ends, output into the log. */
static BOOL run(const wchar_t *command, BOOL wait) {
    wchar_t *line = _wcsdup(command);                /* CreateProcessW may write into it */
    STARTUPINFOW si = {sizeof(si)};
    PROCESS_INFORMATION pi = {0};
    HANDLE log = INVALID_HANDLE_VALUE;
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), NULL, TRUE};
    if (wait && !details) {
        log = CreateFileW(logfile, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_ALWAYS, 0, NULL);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = si.hStdError = log;
    }
    BOOL ok = CreateProcessW(NULL, line, NULL, NULL, wait, details ? 0 : CREATE_NO_WINDOW, NULL, root, &si, &pi);
    DWORD code = 1;
    if (ok) {
        if (wait) {
            WaitForSingleObject(pi.hProcess, INFINITE);
            GetExitCodeProcess(pi.hProcess, &code);
        } else {
            code = 0;
            AllowSetForegroundWindow(pi.dwProcessId);
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
    free(line);
    return ok && code == 0;
}

static BOOL set_up(HWND window) {
    static wchar_t cmd[4 * PATH_MAX_];
    wchar_t *p;
    SetEnvironmentVariableW(L"UV_PYTHON_INSTALL_DIR", p = join(L"userdata\\python")); free(p);
    SetEnvironmentVariableW(L"UV_CACHE_DIR", p = join(L"userdata\\download_cache")); free(p);
    SetEnvironmentVariableW(L"UV_LINK_MODE", L"copy");
    SetEnvironmentVariableW(L"UV_PYTHON_PREFERENCE", L"only-managed");   /* never touch the user's own Python */
    SetEnvironmentVariableW(L"UV_NO_CONFIG", L"1");
    SetEnvironmentVariableW(L"UV_HTTP_TIMEOUT", L"300");
    if (window) PostMessageW(window, WM_STEP, T_STEP1, 0);
    swprintf(cmd, sizeof(cmd) / sizeof(*cmd), L"\"%ls\\bin\\uv.exe\" venv --python 3.12 --allow-existing \"%ls\\userdata\\app\"", root, root);
    if (!run(cmd, TRUE)) return FALSE;
    if (window) PostMessageW(window, WM_STEP, T_STEP2, 0);
    swprintf(cmd, sizeof(cmd) / sizeof(*cmd),
             L"\"%ls\\bin\\uv.exe\" pip install --only-binary :all: --find-links \"%ls\\bin\\wheels\" --python \"%ls\\userdata\\app\\Scripts\\python.exe\" -r \"%ls\\requirements-windows.txt\"",
             root, root, root, root);
    if (!run(cmd, TRUE)) return FALSE;
    run(L"cmd.exe /c rmdir /s /q userdata\\download_cache", TRUE);
    return mark_ready();
}

static BOOL start(void) {
    static wchar_t cmd[2 * PATH_MAX_];
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"PYTHONPATH", root);
    swprintf(cmd, sizeof(cmd) / sizeof(*cmd), L"\"%ls\\userdata\\app\\Scripts\\%ls\" -m nndeck%ls", root,
             details ? L"python.exe" : L"pythonw.exe", details ? L" --debug" : L"");
    return run(cmd, details);
}

static DWORD WINAPI worker(LPVOID window) {
    PostMessageW(window, set_up(window) ? WM_READY : WM_FAILED, 0, 0);
    return 0;
}

static LRESULT CALLBACK proc(HWND w, UINT m, WPARAM a, LPARAM b) {
    switch (m) {
    case WM_STEP: SetWindowTextW(label, T[a]); return 0;
    case WM_READY: PostQuitMessage(0); return 0;
    case WM_FAILED: PostQuitMessage(1); return 0;
    case WM_CLOSE: ShowWindow(w, SW_MINIMIZE); return 0;          /* closing half-way would leave it broken */
    case WM_CTLCOLORSTATIC:
        SetBkColor((HDC)a, RGB(232, 238, 241));
        SetTextColor((HDC)a, RGB(19, 48, 61));
        return (LRESULT)GetClassLongPtrW(w, GCLP_HBRBACKGROUND);
    }
    return DefWindowProcW(w, m, a, b);
}

static int first_start(HINSTANCE me) {
    INITCOMMONCONTROLSEX cc = {sizeof(cc), ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&cc);
    WNDCLASSW c = {0};
    c.lpfnWndProc = proc;
    c.hInstance = me;
    c.hIcon = LoadIconW(me, MAKEINTRESOURCEW(1));
    c.hCursor = LoadCursorW(NULL, MAKEINTRESOURCEW(32512));
    c.hbrBackground = CreateSolidBrush(RGB(232, 238, 241));
    c.lpszClassName = L"nnDeckSetup";
    RegisterClassW(&c);
    HDC screen = GetDC(NULL);
    int dpi = GetDeviceCaps(screen, LOGPIXELSX);
    ReleaseDC(NULL, screen);
#define S(x) MulDiv(x, dpi, 96)
    RECT r = {0, 0, S(480), S(168)};
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&r, style, FALSE);
    int width = r.right - r.left, height = r.bottom - r.top;
    HWND w = CreateWindowExW(0, L"nnDeckSetup", T[T_TITLE], style, (GetSystemMetrics(SM_CXSCREEN) - width) / 2,
                             (GetSystemMetrics(SM_CYSCREEN) - height) / 2, width, height, NULL, NULL, me, NULL);
    HFONT big = CreateFontW(-S(17), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    HFONT small = CreateFontW(-S(14), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    label = CreateWindowW(L"STATIC", T[T_STEP1], WS_CHILD | WS_VISIBLE, S(26), S(24), S(428), S(28), w, NULL, me, NULL);
    HWND bar = CreateWindowW(PROGRESS_CLASSW, NULL, WS_CHILD | WS_VISIBLE | PBS_MARQUEE, S(26), S(62), S(428), S(14), w, NULL, me, NULL);
    HWND hint = CreateWindowW(L"STATIC", T[T_WAIT], WS_CHILD | WS_VISIBLE, S(26), S(94), S(428), S(56), w, NULL, me, NULL);
    SendMessageW(label, WM_SETFONT, (WPARAM)big, TRUE);
    SendMessageW(hint, WM_SETFONT, (WPARAM)small, TRUE);
    SendMessageW(bar, PBM_SETMARQUEE, TRUE, 30);
    ShowWindow(w, SW_SHOW);
    CloseHandle(CreateThread(NULL, 0, worker, w, 0, NULL));
    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    DestroyWindow(w);
    return (int)msg.wParam;
}

static int tell(int what, const wchar_t *extra) {
    static wchar_t text[PATH_MAX_ + 512];
    swprintf(text, sizeof(text) / sizeof(*text), L"%ls%ls", T[what], extra);
    MessageBoxW(NULL, text, L"nnDeck", MB_ICONWARNING);
    return 1;
}

int WINAPI wWinMain(HINSTANCE me, HINSTANCE prev, PWSTR args, int show) {
    (void)prev; (void)show;
    pick_language();
    details = wcsstr(args, L"--details") != NULL;
    GetModuleFileNameW(NULL, root, PATH_MAX_);
    *wcsrchr(root, L'\\') = 0;
    swprintf(logfile, PATH_MAX_, L"%ls\\userdata\\setup_log.txt", root);

    /* Two double-clicks in a row must not set things up twice at the same time. */
    HANDLE once = CreateMutexW(NULL, TRUE, L"Local\\nnDeckLauncher");
    if (GetLastError() == ERROR_ALREADY_EXISTS) return 0;

    wchar_t *folder = join(L"userdata");
    CreateDirectoryW(folder, NULL);
    BOOL folder_ok = GetFileAttributesW(folder) != INVALID_FILE_ATTRIBUTES;
    free(folder);
    if (!folder_ok) return tell(T_WRITE, L"");
    if (details) {
        AllocConsole();
        SetConsoleOutputCP(CP_UTF8);
    }
    if (!ready()) {
        if (!exists(L"bin\\uv.exe")) return tell(T_NO_UV, L"");
        DeleteFileW(logfile);
        if (details ? !set_up(NULL) : first_start(me) != 0) return tell(T_FAIL, logfile);
    }
    BOOL ok = start();
    if (details) {
        wprintf(L"\n");
        system("pause");
    } else if (!ok) {
        return tell(T_FAIL, logfile);
    }
    CloseHandle(once);
    return 0;
}
