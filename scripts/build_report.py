"""실험 리포트 PDF 만들기: docs/report_draft.md → 인쇄용 HTML → A4 PDF (이슈 #192).

과제 노션 제출물 docs/experiment_report.pdf 를 이 스크립트로 만든다. 그림(../notebooks/figures/ 등)은 HTML 안에 넣고,
PDF 는 브라우저(Edge · Chrome)의 headless 인쇄로 만든다. 글꼴은 맑은 고딕 → Windows Edge 로 만들어야 제출본과 같은 모양이다.

    python scripts/build_report.py                  # docs/report_draft.md → docs/experiment_report.pdf
    python scripts/build_report.py --html-only      # PDF 없이 HTML 만 (docs/experiment_report.html, 미리보기용)
    python scripts/build_report.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"

WSL 에서 실행하면 Windows 의 Edge 를 찾아 쓰고(경로는 wslpath 로 바꿈), 없으면 리눅스의 Chrome · Chromium 을 쓴다.
"""
import argparse
import base64
import mimetypes
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / 'docs' / 'report_draft.md'
DEFAULT_PDF = ROOT / 'docs' / 'experiment_report.pdf'
PDF_TITLE = '실험 리포트'

WINDOWS_BROWSERS = [r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
                    r'C:\Program Files\Google\Chrome\Application\chrome.exe']
LINUX_BROWSERS = ['microsoft-edge', 'google-chrome', 'chromium', 'chromium-browser']

CSS = """
@page { size: A4; margin: 18mm 17mm 20mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 9pt 'Malgun Gothic', sans-serif; color: #8B95A1; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; color-scheme: light; background: #FFF; }
body { background: #FFF; max-width: 176mm; margin: 0 auto; font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif;
  font-size: 10.5pt; line-height: 1.7; color: #191F28; word-break: keep-all; }
h1 { font-size: 21pt; line-height: 1.35; margin: 0 0 14px; }
h2 { font-size: 15.5pt; margin: 30px 0 10px; padding-bottom: 6px; border-bottom: 1.5px solid #191F28; break-after: avoid; }
h3 { font-size: 12.5pt; margin: 22px 0 8px; break-after: avoid; }
h4 { font-size: 11pt; margin: 16px 0 6px; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
blockquote { margin: 12px 0; padding: 8px 14px; background: #F2F4F6; color: #4E5968; border-radius: 6px; }
blockquote p { margin: 4px 0; }
hr { border: 0; border-top: 1px solid #D1D6DB; margin: 18px 0; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 14px; font-size: 9.2pt; line-height: 1.5; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 1px solid #D1D6DB; padding: 5px 7px; vertical-align: top; text-align: left; }
th { background: #F2F4F6; font-weight: 700; }
code { font-family: Consolas, monospace; font-size: 0.9em; background: #F2F4F6; padding: 1px 4px; border-radius: 4px; word-break: break-all; }
pre { background: #F7F8FA; border: 1px solid #E5E8EB; border-radius: 6px; padding: 10px 12px; font-size: 8.6pt; line-height: 1.45;
  white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; word-break: normal; }
img { display: block; max-width: 100%; max-height: 120mm; margin: 10px auto; break-inside: avoid; }
p:has(> img) { text-align: center; break-inside: avoid; }
a { color: #191F28; text-decoration: none; }
"""


def _embed_images(body, base_dir, missing):
    """<img src="상대 경로"> 를 data URI 로 바꾼다. 파일이 없으면 그대로 두고 missing 에 적는다."""
    def embed(m):
        src = m.group(2)
        if src.startswith(('http:', 'https:', 'data:')):
            return m.group(0)
        p = (base_dir / src).resolve()
        if not p.is_file():
            missing.append(src)
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or 'image/png'
        return f'{m.group(1)}data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}{m.group(3)}'
    return re.sub(r'(<img[^>]*?src=")([^"]+)(")', embed, body)


def render_html(md_text, base_dir):
    """마크다운 → 인쇄용 HTML 한 장. (html, 못 찾은 그림 목록)"""
    from markdown_it import MarkdownIt
    md = MarkdownIt('commonmark', {'html': True}).enable('table').enable('strikethrough')
    missing = []
    body = _embed_images(md.render(md_text), base_dir, missing)
    head = re.search(r'^# (.+)$', md_text, re.M)
    desc = head.group(1).replace('"', '&quot;') if head else ''
    html = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{PDF_TITLE}</title>'
            f'<meta name="description" content="{desc}"><style>{CSS}</style></head><body>{body}</body></html>')
    return html, missing


def _is_wsl():
    return platform.system() == 'Linux' and 'microsoft' in platform.release().lower()


def _wsl_to_windows(path):
    return subprocess.run(['wslpath', '-w', str(path)], capture_output=True, text=True, check=True).stdout.strip()


def find_browser():
    """(실행 파일, Windows 실행 파일인지). 못 찾으면 (None, False)."""
    if platform.system() == 'Windows':
        return next(((b, True) for b in WINDOWS_BROWSERS if Path(b).exists()), (None, False))
    if _is_wsl():
        for b in WINDOWS_BROWSERS:
            linux_path = '/mnt/' + b[0].lower() + b[2:].replace('\\', '/')
            if Path(linux_path).exists():
                return linux_path, True
    return next(((shutil.which(b), False) for b in LINUX_BROWSERS if shutil.which(b)), (None, False))


def _windows_temp_dir():
    """WSL 에서 본 Windows 임시 폴더 (/mnt/c/Users/.../Temp). 브라우저 프로필은 Windows 디스크에 둬야 빠르고 안전하다."""
    win = subprocess.run(['cmd.exe', '/c', 'echo %TEMP%'], capture_output=True, text=True, cwd='/mnt/c').stdout.strip()
    return Path(subprocess.run(['wslpath', '-u', win], capture_output=True, text=True, check=True).stdout.strip())


def print_pdf(browser, windows_exe, html_path, pdf_path):
    """브라우저 headless 인쇄. 따로 만든 프로필을 써서 열려 있는 브라우저 창과 섞이지 않게 한다.
    WSL 에서 Windows 브라우저를 부르면 경로를 Windows 형식(\\\\wsl.localhost\\...)으로 넘긴다."""
    cross = windows_exe and _is_wsl()
    to_arg = _wsl_to_windows if cross else str
    html_uri = ('file:' + to_arg(html_path).replace('\\', '/')) if cross else html_path.resolve().as_uri()
    with tempfile.TemporaryDirectory(dir=_windows_temp_dir() if cross else None) as profile:
        cmd = [browser, '--headless', '--disable-gpu', '--no-pdf-header-footer',
               f'--user-data-dir={to_arg(profile)}', f'--print-to-pdf={to_arg(pdf_path)}', html_uri]
        subprocess.run(cmd, capture_output=True, timeout=180)
    return pdf_path.exists() and pdf_path.stat().st_size > 0


def count_pages(pdf_path):
    return len(re.findall(rb'/Type\s*/Page[^s]', pdf_path.read_bytes()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--md', type=Path, default=DEFAULT_MD)
    ap.add_argument('--out', type=Path, default=DEFAULT_PDF)
    ap.add_argument('--browser', help='Edge · Chrome 실행 파일 (기본: 자동으로 찾음)')
    ap.add_argument('--html-only', action='store_true', help='PDF 없이 HTML 만 (out 과 같은 이름의 .html)')
    args = ap.parse_args(argv)

    html, missing = render_html(args.md.read_text(encoding='utf-8'), args.md.parent)
    for src in missing:
        print(f'그림 없음: {src}', file=sys.stderr)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.html_only:
        html_out = out.with_suffix('.html')
        html_out.write_text(html, encoding='utf-8')
        print(f'HTML: {html_out}')
        return 0

    browser, windows_exe = (args.browser, args.browser.lower().endswith('.exe')) if args.browser else find_browser()
    if not browser:
        print('Edge · Chrome 을 찾지 못했습니다. --browser 로 실행 파일을 알려 주세요.', file=sys.stderr)
        return 1
    # WSL 에서 Windows 브라우저를 쓸 때는 Windows 가 읽을 수 있는 곳(출력 폴더)에 HTML 을 잠깐 둔다
    html_tmp = out.with_name(f'.{out.stem}.print.html')
    html_tmp.write_text(html, encoding='utf-8')
    try:
        tmp_pdf = out.with_name(f'.{out.stem}.print.pdf')
        tmp_pdf.unlink(missing_ok=True)
        if not print_pdf(browser, windows_exe, html_tmp, tmp_pdf):
            print(f'PDF 인쇄 실패: {browser}', file=sys.stderr)
            return 1
        os.replace(tmp_pdf, out)
    finally:
        html_tmp.unlink(missing_ok=True)
    print(f'PDF: {out} ({count_pages(out)}쪽, 브라우저 {Path(browser).name})')
    return 0 if not missing else 2


if __name__ == '__main__':
    sys.exit(main())
