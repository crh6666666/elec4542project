"""Build an offline preview of the first ten human-authored training questions."""

import base64
import hashlib
import html
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/chartqa"

# These explanations were checked against the downloaded chart images.
ANALYSES = {
    0: ("Yes/no question", "The green Favorable line is labeled 38 in 2015, matching the question, so the answer is Yes. The orange line represents Unfavorable and has a value of 54 in 2015."),
    1: ("Counting", "Read the orange Unfavorable line. The values below 40 occur in 2005, 2006, 2007, 2009, 2010 and 2011. Their values are 35, 29, 39, 38, 36 and 36, giving 6 points. The values in 2008 and 2012 are 42 and 40, respectively, so neither qualifies."),
    3: ("Sum", "The question asks about Favorable. The green line has values of 51 in 2014 and 44 in 2015, so 51 + 44 = 95. Identify the series by its label, then read the years and values."),
    4: ("Find the year", "Locate the green Making progress line. Its values from 2011 to 2015 are 45, 47, 37, 45 and 39. The value 47 corresponds to 2012."),
    5: ("Sum across series", "For 2011, read Making progress = 45, Losing ground = 29 and Same = 25. Using the labeled values, the total is 45 + 29 + 25 = 99."),
}


def main():
    records = json.loads((DATA / "raw/train_human.json").read_text(encoding="utf-8"))[:10]
    manifest = json.loads((DATA / "download_manifest.json").read_text())
    output = DATA / "samples"
    output.mkdir(exist_ok=True)
    samples = []
    cards = []
    image_manifest = {}
    for index, row in enumerate(records):
        image_path = DATA / "images/train" / row["imgname"]
        with Image.open(image_path) as image:
            image.verify()
        image_uri = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode("ascii")
        image_manifest[row["imgname"]] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        sample = {
            "id": f"train/human/{index}", "split": "train", "source": "human",
            "source_row": index, "imgname": row["imgname"],
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "query": row["query"], "label": [row["label"]],
        }
        samples.append(sample)
        explanation = ""
        if index in ANALYSES:
            kind, text = ANALYSES[index]
            explanation = (f'<details><summary>Show example analysis · {html.escape(kind)}</summary>'
                           f'<p>{html.escape(text)}</p></details>')
        cards.append(f'''<article>
<div class="image"><img src="{image_uri}" alt="Chart {html.escape(row['imgname'])}"></div>
<div class="question"><p class="meta">{sample['id']} · {html.escape(row['imgname'])}</p>
<h2>{html.escape(row['query'])}</h2>
<details><summary>Show reference answer</summary><p class="answer">{html.escape(row['label'])}</p></details>
{explanation}</div></article>''')
    (output / "train_first10.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples), encoding="utf-8")
    explanations = [{"id": f"train/human/{index}", "type": kind, "analysis": text,
                     "author": "AI example checked against chart"}
                    for index, (kind, text) in ANALYSES.items()]
    (output / "example_analyses.json").write_text(
        json.dumps(explanations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "image_manifest.json").write_text(json.dumps({
        "repository": manifest["repository"], "commit": manifest["commit"],
        "source_directory": "ChartQA Dataset/train/png", "sha256": image_manifest,
    }, indent=2) + "\n", encoding="utf-8")
    document = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChartQA Training Sample Preview</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f7;color:#182432;font-family:Arial,"PingFang SC",sans-serif;line-height:1.65}
main{max-width:1080px;margin:auto;padding:40px 24px}h1{margin:0;font-size:30px}header{margin-bottom:28px}
header p{color:#526171;margin:8px 0}article{display:grid;grid-template-columns:44% 56%;background:#fff;border:1px solid #dce1e6;border-radius:12px;margin:20px 0;overflow:hidden}
.image{display:flex;align-items:center;justify-content:center;padding:24px;border-right:1px solid #e5e8ec}img{max-width:100%;height:auto;display:block}
.question{padding:24px}h2{font-size:19px;line-height:1.5;margin:10px 0 22px}.meta{font-size:13px;color:#607080;margin:0}
details{border-top:1px solid #e5e8ec;padding:12px 0}summary{cursor:pointer;color:#225e88}.answer{font-size:23px;font-weight:bold;margin:8px 0}
footer{color:#526171;font-size:13px;margin-top:28px}a{color:#225e88}
@media(max-width:680px){main{padding:24px 14px}article{grid-template-columns:1fr}.image{border-right:0;border-bottom:1px solid #e5e8ec}.question{padding:20px}}
@media print{body{background:white}article{break-inside:avoid}details{display:block}}
</style></head><body><main><header><h1>ChartQA Training Sample Preview</h1>
<p>10 training questions · 5 charts. Try answering each question before revealing the reference answer.</p>
<p>Five questions include AI example analyses to help you check your reasoning. These samples are for practice and debugging.</p>
</header>''' + "\n".join(cards) + '''<footer>
<p>Source: the first 10 human-authored questions in the authors' ChartQA training split. Questions and reference answers retain their original wording.</p>
<p><a href="https://github.com/vis-nlp/ChartQA">ChartQA author repository</a> · <a href="train_first10.jsonl">Sample records</a> · <a href="example_analyses.json">Example analyses</a></p>
</footer></main></body></html>'''
    (output / "preview.html").write_text(document, encoding="utf-8")
    # Deliberately handwritten answers for checking the scoring pipeline.
    demo_answers = ["yes", "6", "2014", "95", "2012", "99", "1", "unknown", "Favorable"]
    (output / "demo_predictions.jsonl").write_text("".join(
        json.dumps({"id": sample["id"], "prediction": answer,
                    "origin": "handwritten scoring demo"}, ensure_ascii=False) + "\n"
        for sample, answer in zip(samples, demo_answers)), encoding="utf-8")
    print(f"Prepared {len(samples)} questions, {len(image_manifest)} images and {len(explanations)} example analyses")
    print(output / "preview.html")


if __name__ == "__main__":
    main()
