# 모델 파일 출처와 라이선스

| 파일 | 내용 | 출처 | 라이선스 |
|---|---|---|---|
| `spk.npz`, `count.npz` | 화자 지문(i-vector), 화자 수 판정기 | WavePro에서 직접 학습 | WavePro와 같음 |
| `seg.onnx` | 구간 모델 pyannote segmentation-3.0 (ONNX 변환본) | https://huggingface.co/pyannote/segmentation-3.0 , 변환본 https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models | MIT (`LICENSE-seg.txt`) |
| `spk_nn.onnx` | 화자 지문 모델 3D-Speaker CAM++ (speech_campplus_sv_zh_en_16k-common_advanced, ONNX 변환본) | https://github.com/modelscope/3D-Speaker , 변환본 https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models | Apache-2.0 |

실행기 onnxruntime은 MIT 라이선스다.

파일 확인값(SHA-256): `spk_nn.onnx` 53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b
