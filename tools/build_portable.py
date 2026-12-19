"""폐쇄망 현장 PC용 휴대용 배포판(zip) 생성 (NFR-02, P7).

사용: .venv/Scripts/python tools/build_portable.py
결과: dist/WavePro_portable_v{버전}.zip
  - PyInstaller 폴더 방식: WavePro.exe + 라이브러리 (설치·관리자 권한 불필요)
  - 포함하지 않음: config.local.json(API 키), 음성 데이터, 시험 파일
  - 음성인식 서버 설정(서버 주소·포트·API 키)은 실행 후 [설정] → [음성인식 서버 설정]에서 입력한다.

코드 서명(현장 PC의 Windows 보호 경고 방지):
  코드 서명 인증서가 있으면 환경 변수로 알려 주면 WavePro.exe에 서명한다. 인증서·암호는 저장소에 넣지 않는다.
    WAVEPRO_SIGN_PFX   = 인증서 파일(.pfx) 경로      (또는)
    WAVEPRO_SIGN_SHA1  = 인증서 저장소에 설치된 인증서 지문
    WAVEPRO_SIGN_PASS  = .pfx 암호(있을 때)
    WAVEPRO_SIGN_TS    = 타임스탬프 서버 주소(인증서 발급처 안내 값, 권장)
  지정하지 않으면 서명 없이 만든다(이때는 사용설명서 1장의 '경고 없이 옮기기' 방법으로 배포한다).
"""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from wavepro import __version__  # noqa: E402

NAME = "WavePro"
BUILD = ROOT / "build"
DIST = ROOT / "dist"
APP = DIST / NAME

# 쓰지 않는 Qt 모듈은 빼서 용량을 줄인다
EXCLUDES = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtPdf",
            "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtCharts",
            "PySide6.QtDataVisualization", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtBluetooth",
            "PySide6.QtSvg", "tkinter", "matplotlib", "pytest"]  # QtNetwork·QtOpenGL은 QtMultimedia(재생)가 필요로 함

README = """WavePro {ver} — 음성학습용 Wave/Text 생성기 (폐쇄망 휴대용)
=========================================================

설치
  1) 이 zip을 원하는 폴더에 풉니다. (설치·관리자 권한 불필요, 인터넷 불필요)
     인터넷(브라우저·메신저·메일)으로 받은 zip이면 풀기 전에 zip 파일 [속성] > [차단 해제]를
     체크하세요. 그래야 "Windows의 PC 보호" 경고가 뜨지 않습니다. (USB·사내 공유 폴더로 옮긴 zip은 해당 없음)
  2) WavePro.exe 를 실행합니다.
  3) [저장 폴더] 창에서 원본 음성 폴더(필수)를 지정합니다.

음성인식 서버
  - [설정] > [음성인식 서버 설정]에서 서버 주소, 포트, 접속 방식, API 키, 모델을 입력하고
    [연결 확인]으로 점검합니다. 입력한 값은 WavePro.exe 옆 config.local.json 에 저장됩니다.

주의
  - API 키가 들어 있는 설정 파일은 다른 사람에게 복사하지 마세요.
  - 자세한 사용법: 사용설명서.md
"""


VERSION_INFO = """VSVersionInfo(
  ffi=FixedFileInfo(filevers={t}, prodvers={t}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('041204b0', [
      StringStruct('ProductName', 'WavePro'),
      StringStruct('FileDescription', 'WavePro 음성학습용 Wave/Text 생성기'),
      StringStruct('FileVersion', '{v}'),
      StringStruct('ProductVersion', '{v}'),
      StringStruct('InternalName', 'WavePro'),
      StringStruct('OriginalFilename', 'WavePro.exe')])]),
    VarFileInfo([VarStruct('Translation', [0x0412, 1200])])
  ]
)
"""


def version_file():
    """exe 속성의 제품 이름·버전 정보(이름·버전이 없는 exe는 보안 프로그램이 더 의심한다)."""
    nums = tuple(int(x) for x in __version__.split(".")[:3]) + (0,)
    p = BUILD / "version_info.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(VERSION_INFO.format(t=nums, v=__version__), encoding="utf-8")
    return p


# 음성 변환(FR-49)의 mp3·m4a 디코딩은 Qt 멀티미디어 FFmpeg 백엔드를 쓴다. PyInstaller의 PySide6 훅이 QtMultimedia를
# 쓰면 multimedia 플러그인과 FFmpeg DLL을 함께 넣지만(v0.2.1 배포판에서 확인), 빠지면 현장 PC에서 변환이 '디코딩을
# 지원하지 않습니다'로 실패하므로 빌드 뒤 확인하고, 없으면 설치된 PySide6에서 복사한다.
MEDIA_FILES = ["plugins/multimedia/ffmpegmediaplugin.dll", "avcodec-*.dll", "avformat-*.dll", "avutil-*.dll",
               "swresample-*.dll"]


def ensure_media(app):
    """배포 폴더에 FFmpeg 멀티미디어 플러그인·DLL이 있는지 확인하고, 빠진 것은 PySide6 설치 폴더에서 복사한다."""
    import PySide6
    pkg = Path(PySide6.__file__).parent
    dst = app / "_internal" / "PySide6"
    for pat in MEDIA_FILES:
        if list(dst.glob(pat)):
            continue
        found = list(pkg.glob(pat))
        if not found:
            raise SystemExit(f"PySide6 설치 폴더에 {pat}가 없습니다. 음성 변환(mp3·m4a)을 쓸 수 없는 배포판이 됩니다.")
        for f in found:
            (dst / f.relative_to(pkg)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f.relative_to(pkg))
            print(f"알림: 빠진 멀티미디어 파일을 넣었습니다: {f.relative_to(pkg)}")
    print("멀티미디어(FFmpeg) 플러그인·DLL 확인: " + ", ".join(sorted(p.name for pat in MEDIA_FILES for p in dst.glob(pat))))


def find_signtool():
    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10" / "bin"
    found = sorted(kits.glob("10.*/x64/signtool.exe"))
    return found[-1] if found else shutil.which("signtool")


def sign(exe):
    """환경 변수에 코드 서명 인증서가 지정되어 있으면 서명하고 검증한다. 없으면 False."""
    pfx, sha1 = os.environ.get("WAVEPRO_SIGN_PFX"), os.environ.get("WAVEPRO_SIGN_SHA1")
    if not (pfx or sha1):
        print("알림: 코드 서명 인증서가 지정되지 않아 서명 없이 만듭니다 (WAVEPRO_SIGN_PFX 또는 WAVEPRO_SIGN_SHA1).")
        return False
    tool = find_signtool()
    if not tool:
        raise SystemExit("signtool.exe를 찾지 못했습니다 (Windows SDK 설치 필요).")
    cmd = [str(tool), "sign", "/fd", "SHA256", "/d", "WavePro"]
    if pfx:
        cmd += ["/f", pfx]
        if os.environ.get("WAVEPRO_SIGN_PASS"):
            cmd += ["/p", os.environ["WAVEPRO_SIGN_PASS"]]
    else:
        cmd += ["/sha1", sha1]
    ts = os.environ.get("WAVEPRO_SIGN_TS")
    if ts:
        cmd += ["/tr", ts, "/td", "SHA256"]
    else:
        print("경고: 타임스탬프 서버(WAVEPRO_SIGN_TS)가 없어 인증서가 만료되면 서명도 무효가 됩니다.")
    subprocess.run(cmd + [str(exe)], check=True)
    subprocess.run([str(tool), "verify", "/pa", str(exe)], check=True)
    print(f"서명 완료: {exe}")
    return True


def main():
    shutil.rmtree(BUILD, ignore_errors=True)
    shutil.rmtree(APP, ignore_errors=True)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onedir",
           "--name", NAME, "--paths", str(ROOT / "src"), "--distpath", str(DIST), "--workpath", str(BUILD),
           "--specpath", str(BUILD), "--version-file", str(version_file())]
    for m in EXCLUDES:
        cmd += ["--exclude-module", m]
    fonts = ROOT / "src" / "wavepro" / "assets" / "fonts"
    if fonts.is_dir() and any(fonts.iterdir()):
        cmd += ["--add-data", f"{fonts};wavepro/assets/fonts"]  # theme.load_fonts가 찾는 위치
    models = ROOT / "src" / "wavepro" / "models"
    if models.is_dir() and any(models.glob("*.npz")):
        cmd += ["--add-data", f"{models};wavepro/models"]  # 화자 분리 모델 (diarize·ivector·framenet이 찾는 위치)
    cmd.append(str(ROOT / "src" / "wavepro" / "__main__.py"))
    subprocess.run(cmd, check=True)
    ensure_media(APP)
    sign(APP / f"{NAME}.exe")
    (APP / "읽어보기.txt").write_text(README.format(ver=__version__), encoding="utf-8")
    manual = ROOT / "docs" / "06_manual" / "사용설명서.md"
    if manual.exists():
        shutil.copy(manual, APP / "사용설명서.md")
    for bad in ("config.local.json",):  # 키 파일이 섞이지 않게
        (APP / bad).unlink(missing_ok=True)
    out = DIST / f"{NAME}_portable_v{__version__}.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in APP.rglob("*"):
            z.write(f, Path(NAME) / f.relative_to(APP))
    print(f"완료: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
