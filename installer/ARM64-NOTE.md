# MitoDAM installer — ARM64 note (for later, not built yet)

The same script, `installer/mitodam-setup.iss`, builds the native ARM64
installer. Nothing in the script is x64-specific except the defaults;
override them at compile time.

## ARM64 build (GitHub Actions, windows-11-arm runner)

On the `windows-11-arm` runner, after the ARM64 PyInstaller bundle is
built (`scripts\build_arm64.ps1`, output `dist\arm64\MitoDAM\`):

```powershell
# Install Inno Setup 7 (x64 edition also runs on ARM64 Windows via Prism,
# or use the ARM64-native installer when JRSoftware ships one):
winget install --id JRSoftware.InnoSetup.7 -e -s winget -i

# Compile the SAME script, pointing at the ARM64 bundle:
ISCC.exe installer\mitodam-setup.iss `
  /D "BundleDir=..\dist\arm64\MitoDAM" `
  /D "OutputBaseFilename=MitoDAM-Setup-arm64"
```

That produces `MitoDAM-Setup-arm64.exe`.

## What changes for ARM64 (and what does not)

- `BundleDir` → `dist\arm64\MitoDAM` (the ARM64 PyInstaller onedir bundle).
- `OutputBaseFilename` → `MitoDAM-Setup-arm64` (so the two installers are
  not confused with each other).
- `ArchitecturesAllowed=x64compatible` in the script **must be changed**
  for a true ARM64 installer: use `ArchitecturesAllowed=arm64` and
  `ArchitecturesInstallIn64BitMode=arm64`. The cleanest way is a second
  small define in the script, e.g. `/D "Arch=arm64"`, with the two
  directives reading `{#Arch}compatible` / `{#Arch}` — do that when the
  ARM64 build is wired up, and keep `x64` as the default so the current
  x64 installer keeps building unchanged.
- `UseSetupLdr=x64` stays as-is for the x64 installer. For the ARM64
  installer, Inno Setup 7's 64-bit loader also runs on ARM64 Windows 11
  via Prism emulation; a native ARM64 loader does not exist in Inno Setup
  7, so the loader remains x64-emulated while the installed app itself
  is native ARM64. (The installed `MitoDAM.exe` is what matters for
  performance — the loader only runs for a few seconds during setup.)
- `AppId` (the GUID in the script) **must stay the same** for both
  installers: it is how Windows knows the two installers are the same
  product, so installing the ARM64 build over the x64 build upgrades it
  instead of creating a second entry in Add/Remove Programs.
- `PrivilegesRequired=lowest` (per-user, no UAC prompt) is unchanged.
- Signing: neither installer is code-signed yet. Sign both with the same
  certificate before calling either of them finished.

## Why the x64 installer was built under Wine (for the record)

- Inno Setup 7.1.1's own installer refuses Wine 9.0 (it wants a newer
  Windows build than Wine reports, 10.0.22000), and innoextract 1.13
  cannot parse the 7.1.1 format — so the compiler used was Inno Setup
  7.1.0 (x64 edition), extracted with innoextract 1.13 from the official
  GitHub release, and its 64-bit `ISCC.exe` run under Wine 9.0.
- Inno Setup's Setup engine itself is always a 32-bit x86 binary, even
  in version 7; only the Setup Loader can be 64-bit (`UseSetupLdr=x64`).
  Consequence: the installer cannot be test-installed under Wine in this
  sandbox (no 32-bit Windows execution), so the Wine test only proves the
  64-bit loader starts. The real install test must happen on Windows.
- On GitHub Actions (real Windows runners) none of this matters: install
  Inno Setup 7 normally with winget and compile with ISCC directly.
