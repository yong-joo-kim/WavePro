"""저장 폴더 결정, 파일 이름·번호 규칙, 원본 목록 (FR-01~03, FR-10~12, FR-16).

- 원본 음성인식 Text:        {원본이름}.stt.txt     (미지정 시 원본\\full-stt) — 사용자·자동 분할 공용
- 사용자 분할 음성 Wav:      {원본이름}.part-N.wav  (미지정 시 원본\\manual-part-wav)
- 사용자 분할 음성인식 Text: {원본이름}.stt-N.txt   (미지정 시 원본\\manual-part-stt)
- 자동 분할 음성 Wav:        {원본이름}.part-N.wav  (미지정 시 원본\\auto-part-wav)
- 자동 분할 음성인식 Text:   {원본이름}.stt-N.txt   (미지정 시 원본\\auto-part-stt)
- 병합 음성 Wav:             {키}.merge.wav         (미지정 시 원본\\merge-wav)  — 대화 병합 (FR-35, 생성 옵션 FR-47)
- 병합 음성인식 Text:        {키}.merge.stt.txt·.merge.stt.json (미지정 시 원본\\merge-stt) — 대화 병합 (FR-39)
- 코덱 변환 Wav:             {mp3·m4a 이름}.wav    (미지정 시 원본\\codec-wav) — 음성 변환 (FR-49)
- 코덱 변환 Text:            {mp3·m4a 이름}.stt.txt·.stt.json (미지정 시 원본\\codec-stt) — 변환 후 자동 음성인식 (FR-50)
- 화자분리 음성 Wav:         {원본이름}.spk-A.wav … (미지정 시 원본\\diar-wav) — 화자 분리
- 화자분리 음성인식 Text:    {원본이름}.diar.stt.txt·.diar.stt.json·.diar.json (미지정 시 원본\\diar-stt) — 화자 분리
"""
import json
import os
import re
import threading
from dataclasses import dataclass, fields
from pathlib import Path

from wavepro.audio.wavio import replace_file  # 백신 검사로 잠깐 잠긴 파일 교체 재시도

PART_WAV_RE = re.compile(r"^(?P<base>.+)\.part-(?P<n>\d+)\.wav$", re.IGNORECASE)
PART_TXT_RE = re.compile(r"^(?P<base>.+)\.stt-(?P<n>\d+)\.txt$", re.IGNORECASE)
MERGE_WAV_RE = re.compile(r"^(?P<key>.+)\.merge\.wav$", re.IGNORECASE)
SPK_WAV_RE = re.compile(r"^(?P<base>.+)\.spk-(?P<s>[A-Z])\.wav$", re.IGNORECASE)  # 화자 분리 결과
DEFAULT_SUBDIRS = {"full": "full-stt", "wav": "manual-part-wav", "part_txt": "manual-part-stt",
                   "auto_wav": "auto-part-wav", "auto_txt": "auto-part-stt",
                   "merge_wav": "merge-wav", "merge_txt": "merge-stt", "codec_wav": "codec-wav", "codec_txt": "codec-stt",
                   "diar_wav": "diar-wav", "diar_txt": "diar-stt"}
FOLDER_KEYS = tuple(DEFAULT_SUBDIRS)


@dataclass
class Folders:
    src: str = ""
    full: str = ""      # 원본 음성인식 Text 폴더 (사용자·자동 분할 공용)
    wav: str = ""       # 사용자 분할 음성 Wav 폴더
    part_txt: str = ""  # 사용자 분할 음성인식 Text 폴더
    auto_wav: str = ""  # 자동 분할 음성 Wav 폴더
    auto_txt: str = ""  # 자동 분할 음성인식 Text 폴더
    merge_wav: str = ""  # 병합 음성 Wav 폴더 (v0.2.0)
    merge_txt: str = ""  # 병합 음성인식 Text 폴더 (v0.2.0)
    codec_wav: str = ""  # 코덱 변환 Wav 폴더: 음성 변환(mp3·m4a → .wav) 저장 위치 (v0.3.0, FR-49)
    codec_txt: str = ""  # 코덱 변환 Text 폴더: 변환한 .wav의 자동 음성인식 결과 (FR-50)
    diar_wav: str = ""  # 화자분리 음성 Wav 폴더: 화자별 음성 (v0.2.0)
    diar_txt: str = ""  # 화자분리 음성인식 Text 폴더: 대화록·화자 구간 (v0.2.0)

    def resolve(self, key):
        """지정했으면 그 폴더, 비었으면 원본 아래 기본 폴더."""
        value = getattr(self, key).strip()
        if value:
            return Path(value)
        if not self.src.strip():
            raise ValueError("원본 음성 폴더가 지정되지 않았습니다.")
        return Path(self.src.strip()) / DEFAULT_SUBDIRS[key]

    @property
    def full_dir(self):
        return self.resolve("full")

    @property
    def wav_dir(self):
        return self.resolve("wav")

    @property
    def part_txt_dir(self):
        return self.resolve("part_txt")

    @property
    def auto_wav_dir(self):
        return self.resolve("auto_wav")

    @property
    def auto_txt_dir(self):
        return self.resolve("auto_txt")

    @property
    def merge_wav_dir(self):
        return self.resolve("merge_wav")

    @property
    def merge_txt_dir(self):
        return self.resolve("merge_txt")

    @property
    def codec_wav_dir(self):
        return self.resolve("codec_wav")

    @property
    def codec_txt_dir(self):
        return self.resolve("codec_txt")

    @property
    def diar_wav_dir(self):
        return self.resolve("diar_wav")

    @property
    def diar_txt_dir(self):
        return self.resolve("diar_txt")

    @classmethod
    def from_dict(cls, d):
        """설정 파일의 folders 값으로 만든다. 모르는 키나 문자열이 아닌 값은 무시한다(다른 버전 설정으로도 시작, V3-3)."""
        names = {f.name for f in fields(cls)}
        d = d if isinstance(d, dict) else {}  # 사전이 아니면 기본값으로 시작한다 (V3R-3)
        return cls(**{k: v for k, v in d.items() if k in names and isinstance(v, str)})


FOLDER_LABELS = {"full": "원본 음성인식 Text", "wav": "사용자 분할 음성 Wav", "part_txt": "사용자 분할 음성인식 Text",
                 "auto_wav": "자동 분할 음성 Wav", "auto_txt": "자동 분할 음성인식 Text",
                 "merge_wav": "병합 음성 Wav", "merge_txt": "병합 음성인식 Text", "codec_wav": "코덱 변환 Wav",
                 "codec_txt": "코덱 변환 Text", "diar_wav": "화자분리 음성 Wav", "diar_txt": "화자분리 음성인식 Text"}
MERGE_CONFLICT_MESSAGE = "병합 폴더는 사용자 분할·자동 분할 폴더와 같은 폴더로 지정할 수 없습니다. 빨간 칸을 고치세요."


def _norm(p):
    return os.path.normcase(os.path.abspath(str(p)))


def same_dir(a, b):
    return _norm(a) == _norm(b)


def folder_conflict(folders):
    """사용자 분할 폴더와 자동 분할 폴더가 겹치면 (사용자 키, 자동 키), 아니면 None.
    같은 폴더를 쓰면 번호가 겹쳐 자동분할 저장이 사용자 쌍을 덮어쓰거나 지운다(V3-2)."""
    try:
        for m in ("wav", "part_txt"):
            for a in ("auto_wav", "auto_txt"):
                if _norm(folders.resolve(m)) == _norm(folders.resolve(a)):
                    return m, a
    except ValueError:  # 원본 음성 폴더가 없으면 비교할 수 없다
        pass
    return None


def folder_conflict_message(folders):
    c = folder_conflict(folders)
    if c is None:
        return None
    return (f"'{FOLDER_LABELS[c[0]]}'와 '{FOLDER_LABELS[c[1]]}' 폴더가 같습니다. "
            "사용자 분할과 자동 분할은 서로 다른 폴더를 쓰세요.")


def merge_folder_conflicts(folders):
    """병합 폴더(Wav·Text)가 사용자·자동 분할 폴더와 겹치는 (병합 키, 분할 키) 목록 (FR-02).
    비워 둔 칸은 기본 폴더로 계산하고 대소문자는 무시한다. 원본 음성 폴더가 없으면 빈 목록."""
    out = []
    try:
        for m in ("merge_wav", "merge_txt"):
            for o in ("wav", "part_txt", "auto_wav", "auto_txt"):
                if _norm(folders.resolve(m)) == _norm(folders.resolve(o)):
                    out.append((m, o))
    except ValueError:
        pass
    return out


def merge_conflict_message(folders):
    c = merge_folder_conflicts(folders)
    if not c:
        return None
    names = ", ".join(f"'{FOLDER_LABELS[m]}' = '{FOLDER_LABELS[o]}'" for m, o in c)
    return f"{MERGE_CONFLICT_MESSAGE} ({names})"


def full_stt_path(folders, base):
    return folders.full_dir / f"{base}.stt.txt"


def meta_path(folders, base):
    """원본 인식 단어 시간과 분할 구간 기록: 원본 음성인식 Text 폴더의 {원본이름}.stt.json"""
    return folders.full_dir / f"{base}.stt.json"


def load_meta(folders, base):
    """{"words": [{"word","start","end"}], "parts": {"N": [시작, 끝]}} — 없거나 깨졌으면 빈 기록."""
    return _read_meta(meta_path(folders, base))


def _read_meta(path):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(m, dict):
            return {"words": m.get("words") or [], "parts": m.get("parts") or {}}
    except (OSError, ValueError):
        pass
    return {"words": [], "parts": {}}


def save_meta(folders, base, meta):
    write_text(meta_path(folders, base), json.dumps(meta, ensure_ascii=False, indent=1))


def split_path(folders, base):
    """자동 분할 구간 기록: 원본 음성인식 Text 폴더의 {원본이름}.split.json (자동 분할 폴더에는 학습 파일만 둔다)."""
    return folders.full_dir / f"{base}.split.json"


def load_split(folders, base):
    """{"duration","nr","segments":[{"n","t0","t1","text","selected","flag"}]} — 없거나 깨졌으면 None."""
    try:
        m = json.loads(Path(split_path(folders, base)).read_text(encoding="utf-8"))
        if isinstance(m, dict) and isinstance(m.get("segments"), list) and m.get("version") == 1:
            return m
    except (OSError, ValueError):
        pass
    return None


def save_split(folders, base, data):
    path = split_path(folders, base)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")  # 쓰는 스레드마다 다른 임시 파일
    write_text(tmp, json.dumps({"version": 1, **data}, ensure_ascii=False, indent=1))
    replace_file(tmp, path)


def auto_wav_path(folders, base, n):
    return folders.auto_wav_dir / f"{base}.part-{n}.wav"


def auto_txt_path(folders, base, n):
    return folders.auto_txt_dir / f"{base}.stt-{n}.txt"


def auto_numbers(folders, base):
    return _numbers(folders.auto_wav_dir, PART_WAV_RE, base) | _numbers(folders.auto_txt_dir, PART_TXT_RE, base)


def auto_next_number(folders, base):
    nums = auto_numbers(folders, base)
    return max(nums) + 1 if nums else 1


def auto_remove(folders, base, n):
    for f in (auto_wav_path(folders, base, n), auto_txt_path(folders, base, n)):
        f.unlink(missing_ok=True)


def part_wav_path(folders, base, n):
    return folders.wav_dir / f"{base}.part-{n}.wav"


def part_txt_path(folders, base, n):
    return folders.part_txt_dir / f"{base}.stt-{n}.txt"


def _numbers(directory, regex, base):
    nums = set()
    if directory.is_dir():
        for p in directory.glob(f"{glob_escape(base)}.*"):
            m = regex.match(p.name)
            if m and m.group("base").lower() == base.lower():
                nums.add(int(m.group("n")))
    return nums


def glob_escape(s):
    return re.sub(r"([\[\]\*\?])", r"[\1]", s)


def existing_numbers(folders, base):
    return _numbers(folders.wav_dir, PART_WAV_RE, base) | _numbers(folders.part_txt_dir, PART_TXT_RE, base)


def next_number(folders, base):
    """두 폴더의 기존 번호 중 최댓값 + 1 (FR-12)."""
    nums = existing_numbers(folders, base)
    return max(nums) + 1 if nums else 1


def list_sources(src):
    """원본 폴더의 .wav, 이름순 (FR-03, FR-46).

    만든 파일(분할 `*.part-N.wav`, 화자 분리 결과 `*.spk-X.wav`, 병합 `*.merge.wav`)은 그 원본이 같은 폴더에
    있을 때만 뺀다. 원본이 없는 폴더(분할·화자 분리·병합 저장 폴더를 원본 음성 폴더로 연 경우)에서는
    그 파일들이 곧 작업할 음성이므로 보여 준다(2026-12-20 사용자 보고: 화자 분리 폴더를 열면 목록이 비어 음성인식·
    자동분할을 할 수 없었다)."""
    src = Path(src)
    if not src.is_dir():
        return []
    entries = [p for p in src.iterdir() if p.is_file()]
    names = {p.name.lower() for p in entries}

    def made_here(name):
        for regex in (PART_WAV_RE, SPK_WAV_RE):
            m = regex.match(name)
            if m:  # 원본: {원본이름}.wav, 또는 mp3·m4a에서 만든 화자 분리 결과는 {원본이름} 그대로(예: a.m4a)
                base = m.group("base").lower()
                return base + ".wav" in names or (regex is SPK_WAV_RE and base in names)
        m = MERGE_WAV_RE.match(name)
        if m:  # 병합 파일의 원본: {키}_rx.wav·{키}_tx.wav
            key = m.group("key").lower()
            return key + "_rx.wav" in names or key + "_tx.wav" in names
        return False

    files = [p for p in entries if p.suffix.lower() == ".wav" and not made_here(p.name)]
    return sorted(files, key=lambda p: p.name.lower())


def _pair_dirs(folders):
    """쌍을 세는 폴더: 사용자 분할 음성 Wav 폴더와 자동 분할 음성 Wav 폴더(같은 폴더면 한 번만)."""
    dirs = [folders.wav_dir]
    if folders.auto_wav_dir != dirs[0]:
        dirs.append(folders.auto_wav_dir)
    return dirs


def pair_counts(folders):
    """분할 Wav 폴더들을 한 번만 훑어 원본이름 → 쌍 개수 (FR-03, NFR-03)."""
    counts = {}
    for d in _pair_dirs(folders):
        if d.is_dir():
            for p in d.iterdir():
                m = PART_WAV_RE.match(p.name)
                if m:
                    key = m.group("base").lower()
                    counts[key] = counts.get(key, 0) + 1
    return counts


def pair_count(folders, base):
    return sum(len(_numbers(d, PART_WAV_RE, base)) for d in _pair_dirs(folders))


def read_text(path):
    """UTF-8(BOM 허용)로 읽고, 실패하면 예전 한글 윈도우 형식(CP949)으로 읽는다. 없으면 None."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp949", errors="replace")


def write_text(path, text):
    """UTF-8(BOM 없음)으로 저장 (NFR-08)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_text_new(path, text):
    """파일이 없을 때만 만든다. 이미 있으면(사용자가 먼저 저장함) False — 늦게 온 인식 결과가 덮어쓰지 않게."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return True
    except FileExistsError:
        return False


def write_text_atomic(path, text):
    """UTF-8(BOM 없음)로 임시 파일에 다 쓴 뒤 바꾼다. 쓰다가 멈추거나 실패해도 쓰다 만 파일이 남지 않는다 (NFR-08, NFR-09)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ================= 코덱 변환 Text (FR-50) =================
def codec_txt_path(folders, base):
    return folders.codec_txt_dir / f"{base}.stt.txt"


def codec_json_path(folders, base):
    return folders.codec_txt_dir / f"{base}.stt.json"


def save_codec_result(folders, base, text, words):
    """변환한 .wav의 인식 결과를 원본 음성인식 Text와 같은 형식으로 저장한다(원본 음성인식 Text 폴더로 지정하면 그대로 쓰인다).
    문장(.stt.txt)이 있으면 인식 완료로 보므로 단어 시간을 먼저 쓴다. 같은 폴더를 쓰면 분할 구간 기록(parts)은 유지한다."""
    path = codec_json_path(folders, base)
    meta = _read_meta(path)
    meta["words"] = list(words)
    write_text_atomic(path, json.dumps(meta, ensure_ascii=False, indent=1))
    write_text_atomic(codec_txt_path(folders, base), (text or "").strip())


# ================= 대화 병합 (v0.2.0, FR-35·FR-36·FR-39) =================
def merge_wav_path(folders, key):
    return folders.merge_wav_dir / f"{key}.merge.wav"


def merge_txt_path(folders, key):
    return folders.merge_txt_dir / f"{key}.merge.stt.txt"


def merge_json_path(folders, key):
    return folders.merge_txt_dir / f"{key}.merge.stt.json"


def clear_merge_result(folders, key, offset_ms):
    """[대화병합 실행]·일괄 처리로 쌍 처리를 시작할 때(병합 Wav 생성 여부와 관계없이): 대화록(.merge.stt.txt)은 지우고,
    기록(.merge.stt.json)은 이번에 적용하는 보정값만 담은 기록(단어·발화 없음)으로 바꿔 쓴다 (FR-45, DM-1, ND-1).
    대화록이 없으므로 중지·실패하면 ○ 미처리가 되고, 사용자가 맞춘 보정값은 남는다(FR-34). 병합 Wav는 건드리지 않는다."""
    merge_txt_path(folders, key).unlink(missing_ok=True)
    write_text_atomic(merge_json_path(folders, key), json.dumps(
        {"version": 1, "offset_ms": int(offset_ms), "pending": True, "words": [], "utterances": []}, ensure_ascii=False, indent=1))


def merge_done(folders, key):
    """병합 완료: {키}.merge.stt.txt · .merge.stt.json 두 파일이 모두 있다 (FR-39, v0.3.0 변경).
    병합 Wav는 만들지 않을 수 있으므로(FR-47) .merge.wav는 판단에서 뺀다."""
    return all(p.is_file() for p in (merge_txt_path(folders, key), merge_json_path(folders, key)))


def merge_done_keys(folders):
    """병합 완료한 키(소문자) 집합. 병합 음성인식 Text 폴더를 한 번만 훑는다 (NFR-03, FR-39)."""
    try:
        d = Path(folders.merge_txt_dir)
    except ValueError:
        return set()
    try:
        names = {p.name.lower() for p in d.iterdir()} if d.is_dir() else set()
    except OSError:
        return set()
    return {n[: -len(".merge.stt.txt")] for n in names
            if n.endswith(".merge.stt.txt") and n[: -len(".merge.stt.txt")] + ".merge.stt.json" in names}


def load_merge_record(folders, key):
    """{키}.merge.stt.json 기록. 없거나 깨졌으면 None."""
    try:
        m = json.loads(Path(merge_json_path(folders, key)).read_text(encoding="utf-8"))
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def merge_offset(folders, key):
    """기록된 상담사 시작 보정(ms). 기록이 없으면 0 (FR-34)."""
    m = load_merge_record(folders, key)
    try:
        return int((m or {}).get("offset_ms", 0))
    except (TypeError, ValueError):
        return 0


def merge_agent_side(folders, key):
    """기록된 상담사 파일 'tx'/'rx' (FR-48). 기록·항목이 없거나(v0.3.0 이전 파일) 잘못된 값이면 'tx'."""
    v = (load_merge_record(folders, key) or {}).get("agent_side")
    return v if v in ("tx", "rx") else "tx"


def channel_result(folders, stem):
    """채널 인식 결과 상태 (FR-36): ("words", 단어 목록) 단어 시간 있음 → 다시 인식하지 않는다,
    ("nowords", None) 문장(.stt.txt)은 있으나 단어 시간이 없음, ("none", None) 결과 없음."""
    txt = full_stt_path(folders, stem)
    raw = None
    try:
        raw = json.loads(Path(meta_path(folders, stem)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    words = raw.get("words") if isinstance(raw, dict) else None
    if isinstance(words, list) and words:
        return "words", words
    text = read_text(txt)
    if text is None:
        return "none", None
    if isinstance(words, list) and not text.strip():  # 단어도 문장도 없는 인식 결과(무음 채널)
        return "words", []
    return "nowords", None


def save_channel_result(folders, stem, text, words):
    """채널 인식 결과를 메인 창 ②와 같은 파일에 저장한다. 기존 분할 구간 기록(parts)은 유지한다 (FR-09, FR-36)."""
    meta = load_meta(folders, stem)
    meta["words"] = list(words)
    write_text_atomic(meta_path(folders, stem), json.dumps(meta, ensure_ascii=False, indent=1))
    write_text_atomic(full_stt_path(folders, stem), (text or "").strip())


# ================= 화자 분리 (v0.2.0) =================
def list_diar_sources(src):
    """화자 분리 대상: 메인 파일 목록과 같은 .wav (list_sources 규칙), 이름순.
    mp3·m4a는 보여 주지 않는다 — [음성 변환]으로 .wav를 만든 뒤 쓴다 (2026-12-20 사용자 결정)."""
    return list_sources(src)


def diar_base(src_path):
    """결과 파일 이름의 바탕. 확장자가 다른 같은 이름(a.wav, a.mp3)이 겹치지 않게 wav가 아니면 확장자를 붙인다."""
    p = Path(src_path)
    return p.stem if p.suffix.lower() == ".wav" else f"{p.stem}.{p.suffix[1:].lower()}"


def diar_spk_wav_path(folders, base, letter):
    return folders.diar_wav_dir / f"{base}.spk-{letter}.wav"


def diar_txt_path(folders, base):
    return folders.diar_txt_dir / f"{base}.diar.stt.txt"


def diar_stt_json_path(folders, base):
    return folders.diar_txt_dir / f"{base}.diar.stt.json"


def diar_json_path(folders, base):
    return folders.diar_txt_dir / f"{base}.diar.json"


def diar_done(folders, base):
    """대화록 두 파일이 모두 있으면 화자 분리 완료."""
    try:
        return diar_txt_path(folders, base).is_file() and diar_stt_json_path(folders, base).is_file()
    except ValueError:
        return False


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, obj):
    write_text_atomic(Path(path), json.dumps(obj, ensure_ascii=False, indent=1))
