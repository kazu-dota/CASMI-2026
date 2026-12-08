import base64
import hashlib
import lzma
import zlib

from competition.kaggle.f531_cv.make_notebook import NEW, OLD, Rewriter, embedded_texts


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _b85(text: str) -> str:
    return base64.b85encode(lzma.compress(text.encode())).decode()


def test_nested_sources_and_pins_are_rewritten():
    inner = f"path = '{OLD}/data'\n" + "# pad\n" * 80  # long enough for the base64 pattern
    inner_b64 = base64.b64encode(inner.encode()).decode()
    middle = f"INNER_B64 = '{inner_b64}'\nINNER_SHA = '{_sha(inner)}'\n"
    outer = (
        f"body = decompress(b85decode('{_b85(middle)}'))\nassert sha256(body) == '{_sha(middle)}'\n"
    )
    packed = base64.b64encode(zlib.compress((f"z = '{OLD}'\n" + "x\n" * 400).encode())).decode()
    cell = outer + f"Z = '{packed}'\n"

    rw = Rewriter()
    out = rw.text(cell)
    texts = list(embedded_texts(out))
    assert not any(OLD in t for t in texts)
    assert any(f"'{NEW}/data'" in t for t in texts)
    # outer pin -> rewritten middle text; middle text's pin -> rewritten inner text
    new_middle = next(t for t in texts if t.startswith("INNER_B64"))
    assert _sha(new_middle) in out
    new_inner = next(t for t in texts if t.startswith("path ="))
    assert f"INNER_SHA = '{_sha(new_inner)}'" in new_middle
    assert _sha(middle) not in out


def test_text_without_input_path_is_unchanged():
    text = f"x = decompress(b85decode('{_b85('print(1)' * 50)}'))\n"
    assert Rewriter().text(text) == text
