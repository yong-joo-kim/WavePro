# 변경 이력

## v0.1.0 (2026-12-18)

### 시작
- WavePro 첫 버전. 현장 녹취 WAV에서 음성인식 학습용 `Wav + Text` 쌍을 만드는 윈도우 데스크톱 프로그램(PySide6).
- 패키지 `wavepro`, 실행 파일 `WavePro.bat`/`WavePro.exe`, 설정은 실행 폴더의 `config.local.json`.

### 기본 기능
- 원본 파형·인식: 원본 WAV(PCM 8/16/24/32비트) 파형 표시·재생, 원본 전체 음성인식(단어별 시간 포함, `{원본}.stt.txt`·`.stt.json`).
- 사용자 분할: 파형에서 고른 구간을 분할 Wav와 구간 문장 Text로 저장(30초 제한, 10ms 페이드).
- 자동분할생성: 단어 시간·에너지로 4~15초 구간을 자동 분할해 한꺼번에 저장.
- 노이즈 제거: 원본 전체의 조용한 구간으로 잡음 문턱을 추정하는 스펙트럴 게이팅.
- 대화 병합(F7): `{키}_rx.wav`·`{키}_tx.wav` 쌍을 모노/스테레오로 병합하고 채널별로 인식해 `[mm:ss.cc] 화자: 문장` 대화록 생성. 화자 지정([상담사 파일 tx | rx]), 병합 Wav 생성 옵션, 상담사 시작 보정(±5000ms), 폴더 안 모든 쌍 일괄 처리·중지.
- 음성 변환(F8): mp3·m4a를 Wave PCM 16 bit, 8000 Hz, mono로 변환해 코덱 변환 Wav 폴더에 저장. 변환 후 자동 음성인식(코덱 변환 Text 폴더)과 인식 내용 칸.
- 저장 폴더 9곳: 원본 음성인식 Text(`full-stt`), 사용자 분할 음성 Wav·Text(`manual-part-wav`·`manual-part-stt`), 자동 분할 음성 Wav·Text(`auto-part-wav`·`auto-part-stt`), 병합 음성 Wav·Text(`merge-wav`·`merge-stt`), 코덱 변환 Wav·Text(`codec-wav`·`codec-stt`).
- WAV 쓰기는 원자적 교체(중지·실패 시 쓰다 만 파일을 남기지 않음, 백신 검사 중 교체 실패 시 최대 2초 재시도).
- 화면 글꼴 맑은 고딕 고정, KRDS 색·간격 기준.
- 휴대용 배포판(`tools/build_portable.py`): exe 버전 정보, 인증서 지정 시 코드 서명, FFmpeg 멀티미디어 플러그인 포함 확인.
