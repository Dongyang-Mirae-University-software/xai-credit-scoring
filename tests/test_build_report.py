"""scripts/build_report.py: 리포트 마크다운 → 인쇄용 HTML (이슈 #192). PDF 인쇄(브라우저)는 테스트하지 않는다."""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_report as br  # noqa: E402

PNG = b'\x89PNG\r\n\x1a\n' + b'0' * 8


def _doc(tmp_path):
    (tmp_path / 'figures').mkdir()
    (tmp_path / 'figures' / 'a.png').write_bytes(PNG)
    return ('# XAI 리포트\n\n| 지표 | 값 |\n|---|---|\n| AUC | 0.889 |\n\n'
            '![그림](figures/a.png)\n\n![없는 그림](figures/none.png)\n\n점수 0\\~1000\n')


def test_render_html_embeds_images_and_tables(tmp_path):
    html, missing = br.render_html(_doc(tmp_path), tmp_path)
    assert '<title>실험 리포트</title>' in html and 'content="XAI 리포트"' in html
    assert '<table>' in html and '<td>0.889</td>' in html
    assert 'data:image/png;base64,' + base64.b64encode(PNG).decode() in html
    assert missing == ['figures/none.png'] and 'src="figures/none.png"' in html
    assert '0~1000' in html  # 마크다운 \~ 는 물결표로
    assert '@page' in html and 'Malgun Gothic' in html


def test_html_only_writes_file(tmp_path):
    md = tmp_path / 'report.md'
    md.write_text(_doc(tmp_path), encoding='utf-8')
    out = tmp_path / 'out' / 'report.pdf'
    assert br.main(['--md', str(md), '--out', str(out), '--html-only']) == 0
    assert out.with_suffix('.html').read_text(encoding='utf-8').startswith('<!doctype html>')
    assert not out.exists()


def test_default_paths_point_to_report():
    assert br.DEFAULT_MD.name == 'report_draft.md' and br.DEFAULT_MD.exists()
    assert br.DEFAULT_PDF == br.ROOT / 'docs' / 'experiment_report.pdf'
