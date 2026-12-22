"""python build.py  ->  panorama.html

index.html에 손 인식 모델과 실행 파일을 통째로 넣어 파일 하나로 만든다.
받는 사람은 인터넷이나 설치 없이 panorama.html을 Chrome/Edge로 더블클릭해서 열면 된다.
"""
import base64, json, pathlib

V = pathlib.Path(__file__).parent / 'vendor'; P = V / 'pkg/package'
b64 = lambda p: base64.b64encode(p.read_bytes()).decode()
embed = {'mjs': b64(P / 'vision_bundle.mjs'), 'loader': b64(P / 'wasm/vision_wasm_internal.js'),
         'wasm': b64(P / 'wasm/vision_wasm_internal.wasm'), 'model': b64(V / 'gesture_recognizer.task')}
html = (V.parent / 'index.html').read_text(encoding='utf-8')
mark = '<script id="embed"></script>'
assert html.count(mark) == 1, 'index.html에 embed 자리 표시가 없습니다'
out = V.parent / 'panorama.html'
out.write_text(html.replace(mark, '<script>window.EMBED=' + json.dumps(embed) + '</script>'), encoding='utf-8')
print(f'{out}  {out.stat().st_size / 1e6:.1f} MB')
