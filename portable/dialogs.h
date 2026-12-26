#pragma once
#include <shobjidl.h>
#include <shlobj.h>
#include <shlwapi.h>
#include <exdisp.h>
#include <filesystem>
#include <sstream>
#include <wrl.h>
#include <WebView2.h>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Callback;
using std::wstring;
namespace fs = std::filesystem;

struct ShellString {
    PWSTR value = nullptr;
    ~ShellString() { CoTaskMemFree(value); }
    wstring str() const { return value ? value : L""; }
};

// WebView2 handlers must return before running a modal message loop.
struct Request {
    wstring id, action, key, path, name;
    bool parse(ICoreWebView2WebMessageReceivedEventArgs* args) {
        ShellString message;
        if (FAILED(args->TryGetWebMessageAsString(&message.value))) return false;
        std::wistringstream stream(message.str());
        std::getline(stream,id);
        std::getline(stream,action);
        std::getline(stream,key);
        std::getline(stream,path);
        std::getline(stream,name);
        return !id.empty() && id.find_first_not_of(L"0123456789")==wstring::npos;
    }
};

static wstring dropPath(ICoreWebView2WebMessageReceivedEventArgs* args) {
    ComPtr<ICoreWebView2WebMessageReceivedEventArgs2> ext;
    ComPtr<ICoreWebView2ObjectCollectionView> files;
    ComPtr<IUnknown> entry;
    ComPtr<ICoreWebView2File> file;
    ShellString full;
    if (SUCCEEDED(args->QueryInterface(IID_PPV_ARGS(&ext))) &&
        SUCCEEDED(ext->get_AdditionalObjects(&files)) && files &&
        SUCCEEDED(files->GetValueAtIndex(0,&entry)) && entry &&
        SUCCEEDED(entry.As(&file)) && SUCCEEDED(file->get_Path(&full.value)))
        return full.str();
    return L"";
}

static HRESULT pickPath(HWND owner, const Request& r, wstring& result) {
    const bool folder = r.key==L"dest" || r.key==L"model_root" || r.key==L"comfy";
    const bool exe = r.key==L"python" || r.key==L"ctq";
    ComPtr<IFileOpenDialog> dlg;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&dlg));
    if (FAILED(hr)) return hr;
    DWORD options = FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_DONTADDTORECENT | FOS_NOCHANGEDIR |
                    (folder ? FOS_PICKFOLDERS : FOS_FILEMUSTEXIST);
    if (FAILED(hr=dlg->SetOptions(options))) return hr;
    if (!folder) {
        COMDLG_FILTERSPEC filter = exe ? COMDLG_FILTERSPEC{L"Program",L"*.exe"}
                                       : COMDLG_FILTERSPEC{L"Safetensors",L"*.safetensors"};
        if (FAILED(hr=dlg->SetFileTypes(1,&filter))) return hr;
        if (!r.name.empty()) dlg->SetFileName(r.name.c_str());
    }
    fs::path initial(r.path);
    std::error_code ec;
    if (!fs::is_directory(initial,ec)) initial=initial.parent_path();
    ComPtr<IShellItem> item;
    if (initial.is_absolute() && SUCCEEDED(SHCreateItemFromParsingName(initial.c_str(),nullptr,IID_PPV_ARGS(&item))))
        dlg->SetFolder(item.Get());
    hr=dlg->Show(owner);
    if (hr==HRESULT_FROM_WIN32(ERROR_CANCELLED)) return S_FALSE;
    if (FAILED(hr)) return hr;
    item.Reset();
    if (FAILED(hr=dlg->GetResult(&item))) return hr;
    ShellString full;
    if (SUCCEEDED(hr=item->GetDisplayName(SIGDN_FILESYSPATH,&full.value))) result=full.str();
    return hr;
}

// Reuse only an Explorer window which is actually showing this directory.
static bool activateFolder(const wstring& path) {
    ComPtr<IShellWindows> windows;
    if (FAILED(CoCreateInstance(CLSID_ShellWindows,nullptr,CLSCTX_ALL,IID_PPV_ARGS(&windows)))) return false;
    long count=0;
    windows->get_Count(&count);
    for (long i=0;i<count;++i) {
        VARIANT index{};
        index.vt=VT_I4;
        index.lVal=i;
        ComPtr<IDispatch> disp;
        ComPtr<IWebBrowserApp> browser;
        if (FAILED(windows->Item(index,&disp)) || !disp || FAILED(disp.As(&browser))) continue;
        BSTR url=nullptr;
        if (FAILED(browser->get_LocationURL(&url)) || !url) continue;
        wchar_t actual[32768];
        DWORD size=ARRAYSIZE(actual);
        HRESULT hr=PathCreateFromUrlW(url,actual,&size,0);
        SysFreeString(url);
        if (FAILED(hr)) continue;
        std::error_code ec;
        if (!fs::equivalent(path,actual,ec)) continue;
        SHANDLE_PTR handle=0;
        if (FAILED(browser->get_HWND(&handle))) continue;
        HWND h=reinterpret_cast<HWND>(handle);
        if (!IsWindow(h)) continue;
        if (IsIconic(h)) ShowWindow(h,SW_RESTORE);
        if (GetForegroundWindow()==h || SetForegroundWindow(h)) return true;
    }
    return false;
}

static HRESULT openFolder(HWND owner,const wstring& path) {
    std::error_code ec;
    if (!fs::path(path).is_absolute() || !fs::is_directory(path,ec)) return E_INVALIDARG;
    if (activateFolder(path)) return S_OK;
    PIDLIST_ABSOLUTE pidl=nullptr;
    HRESULT hr=SHParseDisplayName(path.c_str(),nullptr,&pidl,SFGAO_FOLDER,nullptr);
    if (FAILED(hr)) return hr;
    SHELLEXECUTEINFOW exec{};
    exec.cbSize=sizeof(exec);
    exec.hwnd=owner;
    exec.fMask=SEE_MASK_IDLIST | SEE_MASK_FLAG_NO_UI;
    exec.lpIDList=pidl;
    exec.lpVerb=L"open";
    exec.nShow=SW_SHOWNORMAL;
    if (!ShellExecuteExW(&exec)) hr=E_FAIL;
    CoTaskMemFree(pidl);
    return hr;
}
