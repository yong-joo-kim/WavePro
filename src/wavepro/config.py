"""WavePro 설정과 음성인식 서버 설정 (FR-20, NFR-01).

모든 설정은 실행 폴더의 config.local.json 하나에만 저장한다(저장소·배포판에서 제외).
음성인식 서버(서버 주소·포트·접속 방식·API 키·모델)는 [설정] → [음성인식 서버 설정]에서 입력한다.
다른 프로그램의 설정 파일은 읽지 않는다.
"""
import copy
import json
import sys
from pathlib import Path


def app_root():
    if getattr(sys, "frozen", False):  # PyInstaller 배포판
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


CONFIG_PATH = app_root() / "config.local.json"

# 음성인식 서버 기본값 (서버 주소와 API 키는 기본값 없이 처음 한 번 입력한다)
DEFAULT_SERVER = {"scheme": "ws", "host": "", "port": 8081}  # 서버 주소는 PC마다 [음성인식 서버 설정]에서 입력
DEFAULT_MODEL = "model_v2"
# 대화 병합 옵션 기본값: 병합 Wav 생성·모노 (FR-47), 상담사 파일 tx (FR-48)
DEFAULT_MERGE = {"make_wav": True, "wav_channels": "mono", "agent_side": "tx"}
# 음성 변환 옵션 기본값: 변환 후 자동 음성인식 끔 (FR-50)
DEFAULT_CONVERT = {"auto_stt": False}
# 화자 분리 옵션 기본값: 화자 수 자동(0), 분리 후 자동 음성인식 켬
DEFAULT_DIAR = {"n_speakers": 0, "stt": True, "overlap": False}
MAX_DIAR_SPEAKERS = 6

DEFAULT = {
    "model": DEFAULT_MODEL,
    "stt": {"server": dict(DEFAULT_SERVER), "api_key": "", "realtime_pacing": False},
    "nr_level": 2,        # 노이즈 제거: 0 사용 안 함, 1 약, 2 중, 3 강
    # 저장 폴더 7곳(v0.2.0에 병합 폴더 2곳 추가). 두 병합 항목이 없는 예전 설정은 비워 둔 것(기본 폴더)으로 읽는다
    "folders": {"src": "", "full": "", "wav": "", "part_txt": "", "auto_wav": "", "auto_txt": "", "merge_wav": "", "merge_txt": "", "codec_wav": "",
                "codec_txt": "", "diar_wav": "", "diar_txt": ""},
    # 대화 병합 창 도구 모음의 옵션 (v0.3.0): 병합 Wav 생성 여부·채널 "mono"(기본) / "stereo" (FR-47),
    # 상담사 파일 "tx"(기본, rx = 고객) / "rx"(tx = 고객) (FR-48)
    "merge": dict(DEFAULT_MERGE),
    "convert": dict(DEFAULT_CONVERT),  # 음성 변환 창의 옵션 (FR-50)
    "diar": dict(DEFAULT_DIAR),  # 화자 분리 창의 옵션
}

# ZIEUM 스트리밍 음성인식 요청에 쓰는 고정 항목
STT_DEFAULT = {
    "server": dict(DEFAULT_SERVER),
    "api_key": "",
    "auth_header": "X-API-Key",
    "chunk_bytes": 640,
    "call_info": {"call_id": "wavepro", "customer_phone": "", "in_out_bound": "IB", "consultant_id": "wavepro"},
    "models": [DEFAULT_MODEL],
    "realtime_pacing": False,  # 현장 녹취 비교에서 켬·끔 결과가 같았고 끄면 약 11배 빠르다
    "epd": {"auto_epd": True, "speech_start_timeout": 5000.0, "speech_end_silence_length": 1000.0, "max_speech_length": 600000.0},
    "result": {"partial_results": False, "word_alignment": False},
    "retry": {"count": 2, "timeout_s": 30},
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


SECRET_KEYS = ("api_key",)


class Masked(dict):
    """화면에 찍힐 때(repr·str) API 키를 가리는 dict. 값과 저장(json)은 그대로다.
    pytest 오류 화면은 실패한 함수의 인자 값을 그대로 찍으므로 키가 새지 않게 한다 (NFR-01)."""

    def __repr__(self):
        return "{" + ", ".join(f"{k!r}: {mask(v)!r}" if k in SECRET_KEYS and isinstance(v, str) else f"{k!r}: {v!r}"
                               for k, v in self.items()) + "}"

    __str__ = __repr__

    def __deepcopy__(self, memo):
        return Masked(copy.deepcopy(dict(self), memo))


def masked(d):
    """d와 그 안의 dict(한 단계)를 Masked로 감싼다."""
    out = Masked(d)
    for k, v in out.items():
        if isinstance(v, dict) and not isinstance(v, Masked):
            out[k] = Masked(v)
    return out


def load(path=None):
    cfg = copy.deepcopy(DEFAULT)
    p = Path(path or CONFIG_PATH)
    if p.exists():
        try:
            _merge(cfg, json.loads(p.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            pass  # 깨진 설정은 기본값으로 시작
    cfg.pop("cer_config", None)  # 예전 버전 설정 항목 정리
    cfg["merge"] = merge_options(cfg)
    cfg["convert"] = convert_options(cfg)
    cfg["diar"] = diar_options(cfg)
    return masked(cfg)


def convert_options(cfg):
    """음성 변환 옵션을 정리한 새 dict (FR-50). 없거나 잘못된 값은 기본값(자동 음성인식 끔)."""
    m = cfg.get("convert")
    on = m.get("auto_stt") if isinstance(m, dict) else None
    return {"auto_stt": on if isinstance(on, bool) else DEFAULT_CONVERT["auto_stt"]}


def diar_options(cfg):
    """화자 분리 옵션을 정리한 새 dict. 없거나 잘못된 값은 기본값(화자 수 자동·음성인식 켬·겹친 대답 표시 끔)."""
    m = cfg.get("diar")
    m = m if isinstance(m, dict) else {}
    n, stt, ov = m.get("n_speakers"), m.get("stt"), m.get("overlap")
    ok_n = isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= MAX_DIAR_SPEAKERS
    return {"n_speakers": n if ok_n else DEFAULT_DIAR["n_speakers"],
            "stt": stt if isinstance(stt, bool) else DEFAULT_DIAR["stt"],
            "overlap": ov if isinstance(ov, bool) else DEFAULT_DIAR["overlap"]}


def merge_options(cfg):
    """대화 병합 옵션을 정리한 새 dict (FR-47, FR-48). 없거나 잘못된 값은 기본값(생성·모노·상담사 tx)."""
    m = cfg.get("merge")
    m = m if isinstance(m, dict) else {}
    make = m.get("make_wav")
    ch = m.get("wav_channels")
    side = m.get("agent_side")
    return {"make_wav": make if isinstance(make, bool) else DEFAULT_MERGE["make_wav"],
            "wav_channels": ch if ch in ("mono", "stereo") else DEFAULT_MERGE["wav_channels"],
            "agent_side": side if side in ("tx", "rx") else DEFAULT_MERGE["agent_side"]}


def save(cfg, path=None):
    """쓰기 금지 폴더(읽기 전용 USB 등)에 풀어 실행해도 작업은 계속되도록 실패를 돌려주기만 한다."""
    try:
        Path(path or CONFIG_PATH).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except OSError:
        return False


class SttConfigError(Exception):
    pass


def server_of(cfg):
    """설정의 서버 값. 빈 항목은 기본값으로 채운다."""
    srv = dict(DEFAULT_SERVER)
    for k, v in ((cfg.get("stt") or {}).get("server") or {}).items():
        if v:
            srv[k] = v
    return srv


def load_stt(cfg):
    """음성인식 요청 설정을 만든다. 서버 주소나 API 키가 없으면 SttConfigError."""
    stt = copy.deepcopy(STT_DEFAULT)
    stt["server"] = server_of(cfg)
    stt["api_key"] = (cfg.get("stt") or {}).get("api_key", "")
    stt["realtime_pacing"] = bool((cfg.get("stt") or {}).get("realtime_pacing", False))
    if cfg.get("model"):
        stt["models"] = [cfg["model"]]
    if not stt["server"].get("host"):
        raise SttConfigError("음성인식 서버 주소가 없습니다. [설정] → [음성인식 서버 설정]에서 입력하세요.")
    if not stt["api_key"]:
        raise SttConfigError("음성인식 API 키가 없습니다. [설정] → [음성인식 서버 설정]에서 입력하세요.")
    stt["source"] = "WavePro 설정"
    return masked(stt)


def mask(key):
    """화면·로그용 마스킹 (NFR-01): 앞 3자 + ********. 8자 이하는 모두 가린다."""
    if not key:
        return ""
    return key[:3] + "********" if len(key) > 8 else "********"


def server_label(stt):
    s = stt["server"]
    return f"{s['scheme']}://{s['host']}:{s['port']}"
