; MitoDAM — one-click Windows installer (Inno Setup)
; =====================================================
; Double-click MitoDAM-Setup-x64.exe and it installs MitoDAM, like Chrome:
; per-user install, no admin prompt, Start Menu + optional Desktop shortcut,
; proper Add/Remove Programs (Uninstall) entry.
;
; How to build
; ------------
; Windows (or GitHub Actions, see installer/ARM64-NOTE.md):
;   ISCC.exe installer\mitodam-setup.iss
;   (optionally: /D "BundleDir=<path to PyInstaller onedir bundle>")
;
; BundleDir defaults to ..\dist\x64\MitoDAM relative to this script, i.e.
; the x64 PyInstaller bundle produced by scripts\build_x64.ps1.
; For the native ARM64 installer, pass /D "BundleDir=..\dist\arm64\MitoDAM"
; and /D "OutputBaseFilename=MitoDAM-Setup-arm64" instead — same script,
; different bundle. See installer/ARM64-NOTE.md.
;
; App version is read from src\mitodam\__init__.py by the build scripts;
; keep AppVersion below in sync with it (current: 0.3.6).

#ifndef BundleDir
  #define BundleDir "..\\dist\\x64\\MitoDAM"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "MitoDAM-Setup-x64"
#endif

#define AppName "MitoDAM"
#define AppVersion "0.3.6"
#define AppPublisher "Diksuchi"
#define AppURL "https://github.com/Diksuchi11/MitoDAM"

[Setup]
AppId={{88ACC9BF-926E-4A80-BDA0-AB607D56E632}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
VersionInfoVersion={#AppVersion}
; Per-user install, no UAC prompt (Chrome-style). {autopf} then resolves to
; %LOCALAPPDATA%\Programs instead of C:\Program Files.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
; x64-only application (runs natively on x64 Windows; on ARM64 Windows it
; runs via Prism emulation — the native ARM64 installer is a separate build).
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; One less click before install starts:
DisableWelcomePage=yes
WizardStyle=modern
SetupIconFile=mitodam.ico
UninstallDisplayIcon={app}\MitoDAM.exe
UninstallDisplayName={#AppName} {#AppVersion}
OutputBaseFilename={#OutputBaseFilename}
; Speed (user report 14 Dec 2026: installer slow to open, install >2 min
; under x64-on-ARM Prism emulation): keep lzma2+solid — measured
; 2026-12-14, the ONNX models compress 8-24% (SigLIP2 int8 94.6->72.3 MB,
; DINOv2-S 88.5->81.6 MB at xz -6), so nocompression would grow the
; download far more than it saves decompression time, and lzma2/ultra
; would decompress SLOWER on the emulated CPU. The structural wins are
; payload trimming (spec excludes scipy/pywt/imagehash + unused Qt) and
; the vision task's model payload review; native ARM64 removes Prism.
Compression=lzma2
SolidCompression=yes
LZMAUseSeparateProcess=yes
MinVersion=10.0
; 64-bit Setup Loader: the outer setup.exe presents itself as a native
; 64-bit executable (PE32+). Note per Inno Setup's own docs, the Setup
; engine itself is still built as a 32-bit x86 binary in Inno Setup 7 —
; the loader extracts it and runs it. This works on x64 Windows and on
; ARM64 Windows 11 (x64 via Prism emulation), but not on x86 Windows.
UseSetupLdr=x64
; No restart needed; the app is fully self-contained (Python + Qt bundled).
RestartIfNeededByRun=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; The whole PyInstaller onedir bundle: MitoDAM.exe + _internal\ (Python
; runtime, Qt, numpy, OpenCV, app code). Everything the app needs lives
; inside {app}; nothing is written elsewhere except the app's own data
; folder (%LOCALAPPDATA%\MitoDAM) at first run.
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\MitoDAM.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\MitoDAM.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MitoDAM.exe"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
