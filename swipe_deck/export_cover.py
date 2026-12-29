"""Bundle the public cover without the local deck, databases or credentials."""
import base64
import json
from pathlib import Path

STATIC = Path(__file__).parent / "static"


def standalone():
    html = (STATIC / "cover.html").read_text()
    images = {
        p.stem: "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
        for p in sorted((STATIC / "pieces").glob("*.png"))
    }
    return (html.replace("const catalog =", f"const photos = {json.dumps(images)};\nconst catalog =")
            .replace("'pieces/'+key+'.png'", "photos[key]")
            .replace("location.protocol==='file:'", "true")
            .replace('href="./cover.html"', 'href="#"'))


if __name__ == "__main__":
    out = STATIC.parents[1] / ".cache" / "Lemon.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(standalone())
    print(out)
