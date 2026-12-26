#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include "dialogs.h"

static const wchar_t title[]=L"MOSS Image Quantizer";
static HWND mainWindow;
static HANDLE server, job, portPipe, shutdownEvent;
static wstring home, page, pendingFolder;
static ComPtr<ICoreWebView2Controller> controller;
static ComPtr<ICoreWebView2> view;
static Request request;
static constexpr UINT RunDialog=WM_APP+1;
static ULONGLONG closeRequested=0, folderDeadline=0;
static bool dialogOpen=false, ready=false, failed=false;

static void startupError() {
    if (failed) return;
    failed=true;
    MessageBoxW(mainWindow,L"Check the WebView2 Runtime and extract the entire ZIP. Launch.cmd opens the browser version.\n"
        L"WebView2 Runtime と ZIP の展開先を確認してください。Launch.cmd でブラウザー版を起動できます。",title,MB_ICONERROR);
    DestroyWindow(mainWindow);
}

static bool startEngine() {
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    HANDLE writer=nullptr;
    if (!CreatePipe(&portPipe,&writer,&sa,0)) return false;
    SetHandleInformation(portPipe,HANDLE_FLAG_INHERIT,0);
    shutdownEvent=CreateEventW(&sa,FALSE,FALSE,nullptr);
    job=CreateJobObjectW(nullptr,nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!shutdownEvent || !job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&limit,sizeof(limit))) return false;

    auto python=home+L"\\runtime\\python.exe";
    auto app=home+L"\\app\\app.py";
    auto command=L"\""+python+L"\" -X utf8 -B -s \""+app+L"\" --desktop "+
        std::to_wstring(reinterpret_cast<UINT_PTR>(writer))+L" "+std::to_wstring(reinterpret_cast<UINT_PTR>(shutdownEvent));
    int count=0;
    auto args=CommandLineToArgvW(GetCommandLineW(),&count);
    if (args && count==2 && !(GetFileAttributesW(args[1])&FILE_ATTRIBUTE_DIRECTORY)) {
        command+=L" --file \""+wstring(args[1])+L"\"";
    }
    if (args) LocalFree(args);
    STARTUPINFOW si{};
    si.cb=sizeof(si);
    PROCESS_INFORMATION proc{};
    BOOL ok=CreateProcessW(python.c_str(),command.data(),nullptr,nullptr,TRUE,
        CREATE_NO_WINDOW|CREATE_SUSPENDED,nullptr,home.c_str(),&si,&proc);
    CloseHandle(writer);
    if (!ok) return false;
    server=proc.hProcess;
    ok=AssignProcessToJobObject(job,server) && ResumeThread(proc.hThread)!=DWORD(-1);
    if (!ok) TerminateProcess(server,1);
    CloseHandle(proc.hThread);
    return ok!=FALSE;
}

static void respond(const wstring& id,HRESULT result,const wstring& data) {
    view->PostWebMessageAsString((id+(FAILED(result)?L"\nerror\n":L"\nok\n")+data).c_str());
}

static HRESULT receive(ICoreWebView2*,ICoreWebView2WebMessageReceivedEventArgs* args) {
    ShellString source;
    Request r;
    if (FAILED(args->get_Source(&source.value)) || source.str()!=page || !r.parse(args)) return S_OK;
    if (r.action==L"ready") ready=true;
    else if (r.action==L"stay") closeRequested=0;
    else if (r.action==L"drop") {
        auto path=dropPath(args);
        respond(r.id,path.empty()?E_FAIL:S_OK,path);
    } else if (r.action==L"pick" || r.action==L"open") {
        if (dialogOpen) respond(r.id,S_FALSE,L"");
        else {
            request=r;
            dialogOpen=true;
            PostMessageW(mainWindow,RunDialog,0,0);
        }
    }
    return S_OK;
}

static void resizeView() {
    if (!controller) return;
    RECT bounds{};
    GetClientRect(mainWindow,&bounds);
    controller->put_Bounds(bounds);
}

static HRESULT attach(HRESULT hr,ICoreWebView2Controller* c) {
    if (FAILED(hr) || !c || FAILED(c->get_CoreWebView2(&view))) { startupError(); return S_OK; }
    controller=c;
    resizeView();
    ComPtr<ICoreWebView2Settings> settings;
    if (SUCCEEDED(view->get_Settings(&settings))) {
        settings->put_AreDevToolsEnabled(FALSE);
        settings->put_AreDefaultContextMenusEnabled(FALSE);
        settings->put_AreHostObjectsAllowed(FALSE);
    }
    EventRegistrationToken token{};
    view->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
        [](ICoreWebView2*,ICoreWebView2NavigationStartingEventArgs* args)->HRESULT {
            ShellString uri;
            args->get_Uri(&uri.value);
            return args->put_Cancel(uri.str()!=page);
        }).Get(),&token);
    view->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [](ICoreWebView2*,ICoreWebView2NewWindowRequestedEventArgs* args)->HRESULT {
            ShellString uri;
            args->get_Uri(&uri.value);
            if (uri.str().rfind(page+L"runs/",0)==0)
                ShellExecuteW(mainWindow,L"open",uri.value,nullptr,nullptr,SW_SHOWNORMAL);
            return args->put_Handled(TRUE);
        }).Get(),&token);
    view->add_WebMessageReceived(Callback<ICoreWebView2WebMessageReceivedEventHandler>(receive).Get(),&token);
    if (FAILED(view->Navigate(page.c_str()))) startupError();
    return S_OK;
}

static void startView() {
    auto data=home+L"\\data\\WebView2";
    auto cb=Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [](HRESULT result,ICoreWebView2Environment* env)->HRESULT {
            if (FAILED(result) || !env || FAILED(env->CreateCoreWebView2Controller(mainWindow,
                Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(attach).Get()))) startupError();
            return S_OK;
        });
    if (FAILED(CreateCoreWebView2EnvironmentWithOptions(nullptr,data.c_str(),nullptr,cb.Get()))) startupError();
}

static void tick() {
    if (failed || !server) return;
    if (WaitForSingleObject(server,0)==WAIT_OBJECT_0) {
        DWORD code=1;
        GetExitCodeProcess(server,&code);
        if (code) startupError();
        else DestroyWindow(mainWindow);
        return;
    }
    if (portPipe) {
        DWORD count=0;
        if (!PeekNamedPipe(portPipe,nullptr,0,nullptr,&count,nullptr)) { startupError();return; }
        if (count>=2) {
            WORD port=0;
            BOOL ok=ReadFile(portPipe,&port,sizeof(port),&count,nullptr);
            CloseHandle(portPipe);
            portPipe=nullptr;
            if (!ok || !port) { startupError();return; }
            page=L"http://127.0.0.1:"+std::to_wstring(port)+L"/";
            SetTimer(mainWindow,1,250,nullptr);
            startView();
        }
    }
    if (!pendingFolder.empty() && (GetTickCount64()>folderDeadline ||
        GetForegroundWindow()!=mainWindow || activateFolder(pendingFolder))) pendingFolder.clear();
}

static LRESULT CALLBACK windowProc(HWND hwnd,UINT msg,WPARAM w,LPARAM l) {
    switch (msg) {
    case WM_TIMER:tick();return 0;
    case WM_SIZE:resizeView();return 0;
    case WM_MOVE:
        if (controller) controller->NotifyParentWindowPositionChanged();
        return 0;
    case WM_SETFOCUS:
        if (controller) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        return 0;
    case WM_DPICHANGED:{
        auto r=reinterpret_cast<RECT*>(l);
        SetWindowPos(hwnd,nullptr,r->left,r->top,r->right-r->left,r->bottom-r->top,SWP_NOZORDER|SWP_NOACTIVATE);
        return 0;
    }
    case RunDialog:{
        wstring path;
        HRESULT hr;
        pendingFolder.clear();
        if (request.action==L"open") {
            hr=openFolder(hwnd,request.path);
            if (SUCCEEDED(hr)) {
                pendingFolder=request.path;
                folderDeadline=GetTickCount64()+3000;
            }
        } else hr=pickPath(hwnd,request,path);
        dialogOpen=false;
        if (view) respond(request.id,hr,path);
        return 0;
    }
    case WM_CLOSE:
        if (!ready) { DestroyWindow(hwnd);return 0; }
        if (!closeRequested) {
            closeRequested=GetTickCount64();
            view->PostWebMessageAsString(L"close");
        } else if (GetTickCount64()-closeRequested>3000) {
            if (MessageBoxW(hwnd,L"Stop the conversion and quit?\n処理を中止して終了しますか？",title,MB_YESNO|MB_DEFBUTTON2)==IDYES)
                SetEvent(shutdownEvent);
            closeRequested=0;
        }
        return 0;
    case WM_DESTROY:
        KillTimer(hwnd,1);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd,msg,w,l);
}

int WINAPI wWinMain(HINSTANCE instance,HINSTANCE,PWSTR,int show) {
    wchar_t path[32768];
    DWORD n=GetModuleFileNameW(nullptr,path,ARRAYSIZE(path));
    if (!n || n==ARRAYSIZE(path)) return 1;
    home=fs::path(path).parent_path().wstring();
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if (FAILED(OleInitialize(nullptr))) return 1;
    WNDCLASSW wc{};
    wc.hInstance=instance;
    wc.lpfnWndProc=windowProc;
    wc.hCursor=LoadCursorW(nullptr,IDC_ARROW);
    wc.hIcon=LoadIconW(instance,MAKEINTRESOURCEW(101));
    wc.hbrBackground=static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName=L"MossQuantizerDesktop";
    RegisterClassW(&wc);
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA,0,&work,0);
    auto width=std::min<LONG>(MulDiv(1340,GetDpiForSystem(),96),work.right-work.left);
    auto height=std::min<LONG>(MulDiv(940,GetDpiForSystem(),96),work.bottom-work.top);
    mainWindow=CreateWindowW(wc.lpszClassName,title,WS_OVERLAPPEDWINDOW,
        (work.left+work.right-width)/2,(work.top+work.bottom-height)/2,width,height,
        nullptr,nullptr,instance,nullptr);
    if (!mainWindow || !startEngine()) { startupError();return 1; }
    ShowWindow(mainWindow,show);
    SetTimer(mainWindow,1,50,nullptr);
    MSG msg{};
    while (GetMessageW(&msg,nullptr,0,0)>0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (controller) controller->Close();
    view.Reset();
    controller.Reset();
    CloseHandle(job);
    CloseHandle(server);
    CloseHandle(shutdownEvent);
    if (portPipe) CloseHandle(portPipe);
    OleUninitialize();
    return failed?1:0;
}
