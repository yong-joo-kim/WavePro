# WavePro

현장 녹취 WAV에서 음성이 명료한 구간(최대 30초)을 잘라 **음성인식 학습용 `Wav + Text` 쌍**을 만드는 윈도우 데스크톱 프로그램입니다. 고객·상담사로 나뉘어 녹음된 송수신 음성 쌍(기본 rx = 고객, tx = 상담사)을 하나의 음성(모노 또는 스테레오)으로 합치고, 화자가 표시된 대화록을 만드는 **대화 병합** 기능과, mp3·m4a 원본을 음성인식용 Wav로 바꾸는 **음성 변환** 기능, 한 채널 통화 녹음을 화자 A·B…로 나눠 화자별 음성과 대화록을 만드는 **화자 분리** 기능도 제공합니다.

- 현재 버전: **0.3.1** ([변경 이력](CHANGELOG.md))
- 화면: PySide6(Qt), 정부 디지털 서비스 UI/UX 가이드라인(KRDS) 색·간격 기준, 맑은 고딕
- 음성인식: 스트리밍 웹소켓 음성인식 서버(8kHz·16비트·모노)와 연동. 서버 주소·API 키는 PC마다 따로 설정합니다.

## 주요 기능

| 기능 | 내용 |
|---|---|
| 원본 파형·인식 | 원본 WAV(PCM 8/16/24/32비트) 파형 표시·재생, 원본 전체 음성인식(단어별 시간 포함) |
| 사용자 분할 | 파형에서 구간을 골라 분할 Wav와 그 구간의 인식 문장 Text를 저장(30초 제한, 10ms 페이드) |
| 자동분할생성 | 단어 시간·에너지로 4~15초 구간을 자동으로 나눠 한꺼번에 저장 |
| 노이즈 제거 | 원본 전체의 조용한 구간으로 잡음 문턱을 추정하는 스펙트럴 게이팅 |
| 대화 병합 (F7) | `{키}_rx.wav`·`{키}_tx.wav` 쌍(기본 rx = 고객, tx = 상담사, [상담사 파일 tx \| rx]로 바꿈)을 병합(기본 모노 = 두 소리 합, 선택 시 L 고객 / R 상담사 스테레오, 병합 Wav 생성 끔 가능)하고 채널별로 인식해 `[mm:ss.cc] 화자: 문장` 형식 대화록 생성. 상담사 시작 보정(±5000ms), 폴더 안 모든 쌍 일괄 처리 |
| 음성 변환 (F8) | 원본 폴더의 mp3·m4a를 Wave PCM 16 bit, 8000 Hz, 128 kbps, mono로 바꿔 코덱 변환 Wav 폴더(기본 `원본\codec-wav`)에 같은 이름 `.wav`로 저장(체크한 파일 한꺼번에, 이미 있으면 건너뜀·덮어쓰기 선택, 중지 가능). 저장 위치가 원본 음성 폴더이면 변환 뒤 파일 목록·대화 병합 쌍 목록에 바로 반영. [변환 후 자동 음성인식]을 켜면 파일마다 변환이 끝나는 대로 인식해 코덱 변환 Text 폴더(기본 `원본\codec-stt`)에 저장하고 인식한 문장을 창에서 바로 보여 줌 |
| 화자 분리 (F9) | 원본 폴더의 wav(한 채널, mp3·m4a는 음성 변환 뒤)를 화자별로 나눠 화자별 WAV(`{이름}.spk-A.wav` …, 다른 화자 구간 무음)와 대화록(`{이름}.diar.stt.txt`)을 만듦. 화자 수 자동(두 사람 통화에 맞춤) 또는 1~6명 지정, 화자띠·화자만 재생, 구간표에서 화자 고친 뒤 다시 만들기, 일괄 처리·중지(중지하면 처리 전 상태로) |

## 저장 폴더와 파일

저장 폴더를 비워 두면 원본 음성 폴더 아래 다음 폴더를 씁니다. 저장 여부는 파일이 있는지로 판단하며, 기존 파일은 덮어쓰지 않고 다음 번호로 이어서 저장합니다.

| 저장 폴더 창 이름 | 기본 폴더 | 파일 |
|---|---|---|
| 원본 음성인식 Text | `full-stt` | `{원본}.stt.txt`, `{원본}.stt.json`(단어 시간) |
| 사용자 분할 음성 Wav | `manual-part-wav` | `{원본}.part-N.wav` |
| 사용자 분할 음성인식 Text | `manual-part-stt` | `{원본}.stt-N.txt` |
| 자동 분할 음성 Wav | `auto-part-wav` | `{원본}.part-N.wav` |
| 자동 분할 음성인식 Text | `auto-part-stt` | `{원본}.stt-N.txt` |
| 병합 음성 Wav | `merge-wav` | `{키}.merge.wav` |
| 병합 음성인식 Text | `merge-stt` | `{키}.merge.stt.txt`, `{키}.merge.stt.json` |
| 코덱 변환 Wav | `codec-wav` | 음성 변환(F8)한 `{mp3·m4a 이름}.wav` (원본 음성 폴더를 지정하면 원본 옆에 저장) |
| 코덱 변환 Text | `codec-stt` | 변환 후 자동 음성인식 결과 `{mp3·m4a 이름}.stt.txt`, `.stt.json`(단어 시간) |
| 화자분리 음성 Wav | `diar-wav` | 화자 분리(F9)한 화자별 음성 `{이름}.spk-A.wav`, `spk-B.wav` … |
| 화자분리 음성인식 Text | `diar-stt` | 화자 분리 대화록 `{이름}.diar.stt.txt`·`.diar.stt.json`, 화자 구간 `.diar.json` |

## 사용하기 (현장 PC)

1. 배포판 `WavePro_portable_v0.3.1.zip`을 원하는 폴더에 풉니다. 설치·관리자 권한·인터넷이 필요 없습니다.
   인터넷(브라우저·메신저·메일)으로 받은 zip이면 **풀기 전에** zip 파일 [속성] → [차단 해제]를 체크해야 "Windows의 PC 보호" 경고가 뜨지 않습니다.
2. `WavePro.exe`를 실행하고 [저장 폴더] 창에서 원본 음성 폴더를 지정합니다.
3. [설정] → [음성인식 서버 설정]에서 서버 주소·포트·API 키를 입력합니다. 값은 실행 폴더의 `config.local.json`에만 저장됩니다.

자세한 사용법은 [사용설명서](docs/06_manual/사용설명서.md)를 보세요.

## 개발 환경

Python 3.14(3.12 이상), Windows 기준입니다.

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install -e .
```

| 할 일 | 명령 |
|---|---|
| 실행 | `WavePro.bat` (더블클릭) 또는 `.venv\Scripts\python -m wavepro` |
| 전체 시험 (실서버 제외) | `QT_QPA_PLATFORM=offscreen .venv/Scripts/python -m pytest -q` |
| 실서버 연동 시험 | `.venv/Scripts/python -m pytest -m live -s` (서버 설정과 `data/sample/*.wav` 필요) |
| 휴대용 배포판 만들기 | `.venv/Scripts/python tools/build_portable.py` → `dist/WavePro_portable_v{버전}.zip` |

배포판에 코드 서명을 하려면 빌드 전에 환경 변수 `WAVEPRO_SIGN_PFX`(또는 `WAVEPRO_SIGN_SHA1`), `WAVEPRO_SIGN_PASS`, `WAVEPRO_SIGN_TS`를 지정합니다(`tools/build_portable.py` 참고).

## 폴더 구성

```
src/wavepro/
  audio/   WAV 읽기·쓰기, 자르기, 노이즈 제거, 음성인식용 변환, 자동 분할, 대화 병합, mp3·m4a 변환 저장 (Qt 비의존)
  stt/     음성인식 웹소켓 클라이언트, 대화록 만들기
  ui/      메인 창, 대화 병합 창, 음성 변환 창·디코더, 파형·재생, 작업 스레드, 테마
  config.py, paths.py   설정 파일, 저장 폴더·파일 이름 규칙
tests/     단위·화면·실서버 시험 (시험 음성은 코드로 합성)
tools/     배포판 빌드
docs/      계획(01_pm), 요구사항(02_requirements), 화면설계(03_design), 시험(04_test), 사용설명서(06_manual)
harness/   개발 단계(P0~P7) 진행 상태
```

## 보안 주의

- 음성인식 서버 주소와 API 키는 저장소에 넣지 않습니다. PC마다 `config.local.json`에 저장되며 `.gitignore` 대상입니다.
- 현장 녹취 음성(`data/`)과 시험 출력(`tests/_out/`)도 저장소에 넣지 않습니다.
- 화면과 기록에서 API 키는 앞 3자만 보이게 가립니다.
