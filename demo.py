"""Local click-to-reveal notebook demo with original fictional review text."""
from html import escape


def render(sentences,scores,cut,manual_index=None):
    if len(sentences)!=len(scores):
        raise ValueError('score count mismatch')
    items=[]
    for i,(sentence,score) in enumerate(zip(sentences,scores)):
        text=escape(sentence)
        if score>=cut:
            text='<details><summary>Possible spoiler · reveal</summary>'+text+'</details>'
        elif i == manual_index:
            text='<details><summary>Reader warning · reveal missed spoiler</summary>'+text+'</details>'
        else:
            text='<p>'+text+'</p>'
        items.append(text)
    return '<article>'+''.join(items)+'</article>'


def demo(name):
    import numpy as np
    from encoder import encode,predict
    from holdout import load_model
    from prepare import ROOT
    sentences=['The lighthouse scenes kept me reading past midnight.',
               'I kept wondering who had been sending those empty envelopes.',
               'In the final chapter we discover that the missing lighthouse keeper is her father.',
               'The writing is spare and the ending felt earned.']
    rows=[dict(text=s,prev=sentences[:i]) for i,s in enumerate(sentences)]
    model,tok,depth=load_model(name)
    scores=predict(model,encode(rows,tok,depth),tok.pad_token_id)
    return preview(name,sentences,scores,float(np.load(ROOT/(name+'.npz'))['cut']))


def preview(name,sentences,scores,cut):
    """The third sentence of the fixed fictional review contains the twist."""
    head="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spoiler preview · The Lighthouse Letters</title>
<style>
:root{color-scheme:dark;background:#111619;color:#eee8de;font:17px/1.6 system-ui}
main{max-width:680px;margin:7vh auto;padding:0 5vw}
header,small,footer{color:#abc8c8;font-size:.84rem}
header{letter-spacing:.16em;text-transform:uppercase}
h1{font:normal clamp(2.5rem,6vw,4rem)/1.05 Georgia;margin:.5em 0}
article{border-block:1px solid #3d4c50;padding:1em 0;margin:2em 0;font:1.3rem/1.55 Georgia}
details{background:#1c2b30;border-radius:.5rem;padding:.75em;margin:1em 0}
summary{color:#8de3d1;font:600 1rem/1.6 system-ui;cursor:pointer}
summary:focus-visible,button:focus-visible{outline:3px solid #ffd79e}
button{cursor:pointer;display:block;margin:1em 0;background:#c5e8df;color:#142828;border:0;border-radius:.4em;padding:.7em 1em;font:inherit}
</style><main><header>Reading notes / 01</header><h1>The Lighthouse Letters</h1>
<small>Fictional review · scored on a Kaggle T4</small>"""
    warning = ""
    if scores[2] < cut:
        warning = ("<p>The model missed the twist in sentence 3. The cover below is a manual "
                   "warning for this example. Reveal it to compare with the model.</p>")
    return (head+warning+render(sentences,scores,cut,manual_index=2)+
            '<button onclick="document.querySelectorAll(\'article details\').forEach(d=>d.open=false)">Hide spoilers again</button>'+
            '<details><summary>Inspect model scores</summary><p>'+escape(name)+
            f' · cutoff {cut:.3f}</p><ol>'+''.join(f'<li>{x:.3f}</li>' for x in scores)+
            '</ol></details><footer>Scores are logits. Higher means more likely to be flagged. The model can miss spoilers. This is an offline preview with fixed predictions.</footer></main></html>')


if __name__=='__main__':
    import sys
    from pathlib import Path
    Path(sys.argv[2]).write_text(demo(sys.argv[1]))
