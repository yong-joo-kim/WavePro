"""대화 병합 순수 로직 (FR-32, FR-34, FR-35, FR-42). Qt에 의존하지 않는다.

- 짝 찾기: 원본 폴더에서 이름 끝이 `_rx.wav`/`_tx.wav`(대소문자 무시)이고 키가 같은 두 파일을 한 쌍으로 묶는다.
- 화자 지정(FR-48, v0.3.0): 어느 파일이 상담사인지는 설정값 agent_side("tx" 기본 | "rx")로 정한다.
  파일 쪽(rx/tx)과 역할(고객 "cust" / 상담사 "agent")의 대응은 이 모듈의 role_sides·side_role·speaker_name 한 곳에서만 한다.
  파일을 다루는 곳(읽기·채널 인식 결과·기록의 speaker)은 파일 쪽, 맞춤·저장·재생·화면은 역할 기준이다.
- 맞춤: 높은 샘플레이트로 변환, 모노화, 상담사 시작 보정(상담사로 지정된 파일에 적용. +는 상담사 앞에 무음,
  −는 상담사 앞부분 잘라냄), 짧은 쪽 끝 무음으로 두 채널 길이를 같게 한다.
- 병합 음성 저장(FR-47, v0.3.0): 모노(기본)는 두 신호를 그대로 더한 뒤 [-1, 1]을 넘는 표본만 자르고,
  스테레오는 L = 고객, R = 상담사(어느 파일이든). 비트 수는 두 원본 중 큰 쪽. 노이즈 제거·페이드는 하지 않는다.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wavepro.audio import convert, wavio

RXTX_RE = re.compile(r"^(?P<key>.+)_(?P<side>rx|tx)\.wav$", re.IGNORECASE)
_EXCLUDE_RE = (re.compile(r"\.merge\.wav$", re.IGNORECASE), re.compile(r"\.part-\d+\.wav$", re.IGNORECASE))
OFFSET_MIN_MS, OFFSET_MAX_MS = -5000, 5000   # 상담사 시작 보정 입력 범위 (OI-11)
WAV_CHANNELS = {"mono": 1, "stereo": 2}       # 병합 Wav 채널 설정값 → 채널 수 (FR-47)

# ---------- 화자 지정: 파일 쪽 ↔ 역할 대응 (FR-48) ----------
SIDES = ("rx", "tx")                          # 파일 쪽
ROLES = ("cust", "agent")                     # 역할 순서: 고객 먼저(파형 ①·스테레오 L·인식 차례 2/4·같은 시각이면 고객 먼저)
ROLE_NAME = {"cust": "고객", "agent": "상담사"}
AGENT_SIDES = ("tx", "rx")                    # 상담사로 지정할 수 있는 파일 쪽
DEFAULT_AGENT_SIDE = "tx"                     # 기본: tx = 상담사, rx = 고객
TARGETS = ("both", "cust", "agent")           # 재생 대상: 양쪽 / 고객만 / 상담사만 (역할 기준)


def norm_agent_side(v):
    """상담사 파일 설정값 정리. 'tx'/'rx'가 아니면 기본값 'tx' (기록이 없던 예전 파일도 'tx')."""
    return v if v in AGENT_SIDES else DEFAULT_AGENT_SIDE


def role_sides(agent_side=DEFAULT_AGENT_SIDE):
    """역할 → 파일 쪽 {"cust": "rx"|"tx", "agent": "tx"|"rx"}."""
    a = norm_agent_side(agent_side)
    return {"cust": "rx" if a == "tx" else "tx", "agent": a}


def side_role(side, agent_side=DEFAULT_AGENT_SIDE):
    """파일 쪽 'rx'/'tx' → 역할 'cust'/'agent'."""
    return "agent" if side == norm_agent_side(agent_side) else "cust"


def speaker_name(side, agent_side=DEFAULT_AGENT_SIDE):
    """파일 쪽 → 화자 이름(고객/상담사)."""
    return ROLE_NAME[side_role(side, agent_side)]


def side_label(side, agent_side=DEFAULT_AGENT_SIDE):
    """진행·오류 글자용 '고객(rx)' / '상담사(tx)'."""
    return f"{speaker_name(side, agent_side)}({side})"


@dataclass
class PairEntry:
    """대화 병합 쌍. 한쪽만 있으면 짝 없음."""
    key: str
    rx: Path | None = None
    tx: Path | None = None

    @property
    def complete(self):
        return self.rx is not None and self.tx is not None

    @property
    def missing(self):
        """없는 쪽 'rx'/'tx', 짝이 있으면 None."""
        if self.rx is None:
            return "rx"
        if self.tx is None:
            return "tx"
        return None


def side_of(name):
    """파일 이름에서 (키, 'rx'|'tx'). 규칙 밖이거나 병합·분할 파일이면 None."""
    name = Path(name).name
    if any(r.search(name) for r in _EXCLUDE_RE):
        return None
    m = RXTX_RE.match(name)
    if not m:
        return None
    return m.group("key"), m.group("side").lower()


def pairs_from_files(files):
    """파일 경로 목록 → 키 순서(대소문자 무시)의 PairEntry 목록 (FR-32)."""
    found = {}
    for p in files:
        s = side_of(p)
        if s is None:
            continue
        key, side = s
        e = found.setdefault(key.lower(), PairEntry(key))
        setattr(e, side, Path(p))
    return [found[k] for k in sorted(found)]


def find_pairs(src):
    src = Path(src)
    if not src.is_dir():
        return []
    return pairs_from_files(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def partner_keys(files):
    """짝이 있는 rx/tx 파일 경로(str, 소문자) → 키. 메인 파일 목록의 병합 표시에 쓴다 (FR-46)."""
    out = {}
    for e in pairs_from_files(files):
        if e.complete:
            out[str(e.rx).lower()] = e.key
            out[str(e.tx).lower()] = e.key
    return out


def valid_offset(text):
    """보정 입력 문자열 → 정수 ms, 범위 밖·정수 아님이면 None (FR-34, OI-11)."""
    t = str(text).strip().replace("−", "-")
    if not re.fullmatch(r"[+-]?\d+", t):
        return None
    v = int(t)
    return v if OFFSET_MIN_MS <= v <= OFFSET_MAX_MS else None


@dataclass
class Prepared:
    """샘플레이트를 맞추고 모노로 만든 두 채널 (보정 전, 파일 쪽 기준). 보정을 바꿀 때마다 다시 변환하지 않도록 따로 둔다."""
    rate: int
    sampwidth: int
    rx: np.ndarray
    tx: np.ndarray


def to_mono(samples):
    """(frames, channels) → 모노 1차원. 스테레오는 두 채널 평균 (FR-34)."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    return np.ascontiguousarray(x, dtype=np.float32)


def prepare(rx_audio, tx_audio):
    """두 Audio를 높은 샘플레이트로 맞추고 모노로 만든다. 비트 수는 큰 쪽."""
    rate = max(rx_audio.rate, tx_audio.rate)
    rx = convert.resample(to_mono(rx_audio.samples), rx_audio.rate, rate)
    tx = convert.resample(to_mono(tx_audio.samples), tx_audio.rate, rate)
    return Prepared(rate, max(rx_audio.info.sampwidth, tx_audio.info.sampwidth),
                    np.asarray(rx, np.float32), np.asarray(tx, np.float32))


def apply_offset(prep, offset_ms, agent_side=DEFAULT_AGENT_SIDE):
    """상담사로 지정된 파일에 보정을 적용하고 길이를 맞춘 (고객, 상담사) — 역할 순서 (FR-34, FR-48).
    기본(tx = 상담사)이면 (rx, tx)와 같다. 두 배열 길이 = 두 채널 중 긴 쪽."""
    sides = role_sides(agent_side)
    n = int(round(abs(int(offset_ms)) * prep.rate / 1000))
    agent = getattr(prep, sides["agent"])
    if offset_ms > 0:
        agent = np.concatenate([np.zeros(n, np.float32), agent])
    elif offset_ms < 0:
        agent = agent[n:]
    cust = getattr(prep, sides["cust"])
    length = max(len(cust), len(agent))
    cust = np.pad(cust, (0, length - len(cust)))
    agent = np.pad(agent, (0, length - len(agent)))
    return cust.astype(np.float32), agent.astype(np.float32)


def stereo(cust, agent):
    """L = 고객, R = 상담사 2채널 (frames, 2). 인자는 역할 순서."""
    return np.ascontiguousarray(np.stack([cust, agent], axis=1), dtype=np.float32)


def mono(cust, agent):
    """고객 + 상담사를 그대로 더한 1채널 (frames, 1). [-1, 1]을 넘는 표본만 자른다(평균 아님, FR-47)."""
    return np.ascontiguousarray(np.clip(cust.astype(np.float32) + agent.astype(np.float32), -1.0, 1.0)[:, None], dtype=np.float32)


def merge_signal(cust, agent, channels):
    """저장용 병합 신호. channels 1 = 모노 합, 2 = 스테레오(L 고객, R 상담사)."""
    if channels == 1:
        return mono(cust, agent)
    if channels == 2:
        return stereo(cust, agent)
    raise ValueError(f"병합 Wav 채널 수는 1 또는 2입니다 ({channels})")


def play_signal(cust, agent, target):
    """재생용 신호 (FR-42). 양쪽은 L·R 2채널, 고객만('cust')·상담사만('agent')은 그 채널만(양쪽 스피커로) 소리 낸다."""
    if target == "cust":
        return cust[:, None].astype(np.float32)
    if target == "agent":
        return agent[:, None].astype(np.float32)
    return stereo(cust, agent)


def read_pair(entry):
    """쌍의 두 파일을 읽는다. 지원하지 않는 형식이면 wavio.UnsupportedWav (NFR-05). 원본은 읽기만 한다 (NFR-09)."""
    return wavio.read(entry.rx), wavio.read(entry.tx)


def write_merge(path, prep, offset_ms, abort=None, channels=2, agent_side=DEFAULT_AGENT_SIDE):
    """병합 음성을 저장한다. 임시 파일에 다 쓴 뒤 교체하므로 쓰다 만 파일이 남지 않는다 (FR-35, NFR-09).
    channels: 1 모노 합 / 2 스테레오 (FR-47). 화면의 기본값(모노)은 호출하는 쪽이 정한다.
    agent_side: 상담사 파일 (FR-48). 보정 대상과 스테레오 R 채널이 이 파일이다.
    돌려주는 값: (프레임 수, 샘플레이트, 비트 수)."""
    cust, agent = apply_offset(prep, offset_ms, agent_side)
    wavio.write(path, merge_signal(cust, agent, channels), prep.rate, prep.sampwidth, replace=True, abort=abort)
    return len(cust), prep.rate, prep.sampwidth * 8
