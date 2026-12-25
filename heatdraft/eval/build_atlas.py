"""The Project Atlas: the whole project on one page, in plain language, as one self-contained HTML file and a PDF.

Design: the first Atlas (reports/technical/HeatDraft_Project_Atlas.html). Numbers: the files behind the thesis paper.
Equations: those of the paper, typeset while building. Fonts, pictures and equations are stored inside the HTML file.
Run from the repository root (needs Chrome): python -X utf8 -m heatdraft.eval.build_atlas
"""
from __future__ import annotations

import base64
import html
import json
import re

import numpy as np

from heatdraft.eval.build_plain_site import ADD, COL, GLOSSARY, HD, NAME, OUT, RANK, REF, RF, ROOT, XGB, A, explorer_data, mae, table, transfer
from paper.build_paper import KATEX_JS, katex_files

SRC = OUT / "technical" / "HeatDraft_Project_Atlas.html"
DST = OUT / "share" / "HeatDraft_Project_Atlas.html"
SECTIONS = (("overview", "Overview"), ("map", "The steps"), ("routes", "Mechanisms"), ("try", "Try it"), ("equations", "In detail"), ("learning", "Learning"),
            ("data", "Data"), ("results", "Results"), ("limits", "Limits"), ("history", "History"), ("words", "Word list"))

m = lambda t: f'<span class="k" data-t="{html.escape(t)}"></span>'
rich = lambda s: re.sub(r"\$([^$]+)\$", lambda q: m(q[1]), s)

STAGES = (
    ("Check the input", "Is this record complete enough to use?",
     "The program checks which molecule was tested, on which membrane, and at what acidity (pH) and pressure. All values are converted to the same units. If something essential is missing or contradictory, it gives no prediction.",
     (), "A clean record with consistent units"),
    ("Describe the water and the molecule’s size", "How large is the molecule as it moves through water?",
     "Large molecules spread more slowly in water than small ones, so the speed of spreading gives a radius. Temperature matters because warm water flows more easily. Long, thin molecules can enter a pore end-on, so their radius is reduced a little.",
     (("Radius from the speed of spreading", r"r_s=\frac{k_BT_0}{6\pi\mu_{25}D_{25}}", "$r_s$ is the radius, $D_{25}$ the speed of spreading (diffusivity) and $\\mu_{25}$ the thickness (viscosity) of water, both at 25 °C. $k_B$ is a constant of nature and $T_0$ is 25 °C in kelvin."),
      ("Radius used at the pore entrance", r"r_e=(1-w)\,r_s+w\min(r_s,r_{\min})", "$r_{\\min}$ is the radius of the molecule seen from its narrowest side. The weight $w$ is 0 for round molecules and at most 0.35 for long ones.")),
     "Molecule radius and speed of movement"),
    ("Work out the molecule’s charge", "Is the molecule electrically charged at this acidity?",
     "Many molecules gain or lose a charge as the acidity changes, so a sample often holds a mixture of forms. The program calculates the share of each form. It also calculates how far electrical forces reach in this water: dissolved salt shortens that distance.",
     (("Average charge", r"\bar z=\sum_j\alpha_j z_j", "$\\alpha_j$ is the share of form $j$ and $z_j$ its charge."),
      ("Reach of electrical forces", r"\lambda_D=\sqrt{\frac{\varepsilon_0\varepsilon_bR_gT}{2F^2I}}", "$I$ is the salt content. The reach is 9.6 nm at 1 millimole of salt per litre and 0.96 nm at 100. The other symbols describe water, temperature $T$ and constants of nature.")),
     "Charge of the molecule and reach of electrical forces"),
    ("Describe the membrane", "How wide are the pores, and how strongly are they charged?",
     "A list of 47 commercial membranes supplies the typical pore radius, the spread of pore sizes and other properties. The program adjusts the radius for pressure and works out the electrical charge of the pore wall at this acidity. Water close to the wall is ordered, which makes it a poorer surrounding for charged molecules.",
     (("Pore radius under pressure", r"r_p=r_{p,0}\left[1-\min\!\left(\frac{\Delta P}{E_c},\,0.20\right)\right]", "$r_{p,0}$ is the listed radius, $\\Delta P$ the pressure and $E_c$ the assumed stiffness of the membrane."),
      ("Effect of the ordered water", r"\varepsilon_p=\varepsilon_b-(\varepsilon_b-\varepsilon^*)(2t-t^2)", "$\\varepsilon$ measures how well water shields a charge: $\\varepsilon_b$ in open water, $\\varepsilon^*$ in the ordered layer, $\\varepsilon_p$ on average in the pore. $t$ is the thickness of the layer (0.28 nm) divided by the pore radius.")),
     "Pore size, charge and shielding inside the pore"),
    ("Calculate the water flow", "How fast does water pass, and how much builds up at the surface?",
     "Pressure pushes water through the membrane. Dissolved salt is held back and collects at the surface, where it works against the pressure. More flow causes more build-up, and more build-up reduces the flow, so the program repeats the calculation until both values agree.",
     (("Water flow", r"J_w=A(T)\left[\Delta P-\sigma_{\rm salt}\,\pi_b\exp\!\left(\frac{J_w}{k_{\rm mt}}\right)\right]", "$J_w$ is the water flow, $A(T)$ how easily the membrane lets water through and $\\pi_b$ the counter-pressure of the salt. $\\sigma_{\\rm salt}$ says how well the membrane holds back salt. $k_{\\rm mt}$ says how quickly the passing water carries substances away from the surface."),),
     "Water flow and build-up at the surface"),
    ("Decide which mechanism applies", "What will hold this molecule back?",
     "The program compares the molecule’s radius with the pore’s radius and looks at charge, salt content and membrane type. It then gives each of the six mechanisms a weight. The weights change gradually, so a small change of the input never causes a jump in the result.",
     (("Size ratio", r"\lambda=\frac{r_e}{r_p}", "Molecule radius divided by pore radius. Above 1, the molecule is wider than a typical pore."),),
     "A weight for each mechanism"),
    ("Calculate how much passes", "What share gets through the membrane itself?",
     "For a pore, the program multiplies the effects of size, charge, ordered water and attraction to the wall. It then accounts for drag inside the pore and averages over all pore sizes. In dense reverse osmosis membranes there are no open pores: an uncharged molecule dissolves in the plastic and slowly moves through it.",
     (("Entering a pore", r"\Phi=\Phi_s\,\Phi_D\,\Phi_B\,\Phi_{\rm im}\,\Phi_{\rm aff},\qquad \Phi_s=(1-\lambda)^2", "Each $\\Phi$ is one effect: size ($\\Phi_s$), wall charge ($\\Phi_D$), ordered water ($\\Phi_B$ and $\\Phi_{\\rm im}$) and attraction to the wall ($\\Phi_{\\rm aff}$). A value of 1 means no effect."),
      ("Passing through a pore", r"P=\frac{K_c\Phi}{1-(1-K_c\Phi)\,e^{-Pe}}", "$P$ is the share that passes. $K_c$ describes drag in the pore, and $Pe$ compares being carried by the water with spreading on its own."),
      ("Average over all pores", r"\bar P=\frac{\int f(r)\,r^4P(r)\,dr}{\int f(r)\,r^4\,dr}", "$f(r)$ is the share of pores with radius $r$. The factor $r^4$ is there because a pore twice as wide carries sixteen times the water."),
      ("Passing through dense plastic", r"P_1=\frac{B}{J_w+B}", "$B$ says how easily the substance moves through the plastic. More water flow dilutes it and lowers the share.")),
     "Share held back by the membrane itself"),
    ("Correct for the build-up", "What would a laboratory measure?",
     "The membrane faces more concentrated water than the feed, so more of the substance gets through than the feed concentration suggests. The measured rejection is therefore lower than what the membrane itself achieves.",
     (("Measured rejection", r"R=\frac{R_{\rm int}\,e^{-J_w/k_{\rm mt}}}{1-R_{\rm int}\left(1-e^{-J_w/k_{\rm mt}}\right)}", "$R_{\\rm int}$ is the rejection of the membrane itself and $R$ the measured one. The ratio $J_w/k_{\\rm mt}$ grows with the water flow and falls with better mixing."),),
     "Rejection as a laboratory would measure it"),
    ("Correct for sticking", "Was the test long enough?",
     "Some water-repelling substances first stick to the membrane, which makes a short test look better than it is. When the test duration is known, the program raises its prediction for a short test accordingly. The effect fades with time.",
     (("Time until the membrane is saturated", r"t_b=\frac{m\,q}{J_w\,c_f}", "$m$ is the mass of membrane, $q$ the amount it can hold and $c_f$ the concentration in the water."),),
     "The predicted rejection"),
)

ROUTES = (
    ("Dense membrane", "Caffeine on a reverse osmosis membrane", "The membrane has no open pores. The molecule dissolves in the plastic and slowly moves through it.", "How well the substance dissolves in the plastic, and the water flow.", (1, 4, 6, 7)),
    ("Uncharged molecule", "Caffeine on a nanofiltration membrane", "The molecule passes if it fits a pore. A small share can also move through the plastic between the pores.", "The size ratio and the spread of pore sizes.", (1, 3, 4, 6, 7)),
    ("Charged molecule", "Ibuprofen in neutral water", "The pore wall is usually negative and repels negative molecules. The ordered water at the wall keeps charged molecules out as well.", "Acidity and salt content, in addition to size.", (1, 2, 3, 4, 6, 7)),
    ("Both charges at once", "Glycine, an amino acid", "The positive and negative charge cancel, so the wall neither repels nor attracts the molecule. Both charges still avoid the ordered water.", "Size and the ordered water at the wall.", (1, 2, 3, 4, 6, 7)),
    ("PFAS chemical", "PFOS", "These molecules have a long, water-repelling tail and a charged end. They are handled like charged molecules but with their own adjustments.", "Size, charge and attraction to the wall.", (1, 2, 3, 4, 6, 7)),
    ("Too wide for the pore", "A steroid hormone", "The molecule is much wider than the pores and passes only through small flaws in the membrane.", "The number of flaws.", (1, 3, 4, 6, 7)),
)
SHORT = ("Input", "Molecule size", "Charge", "Membrane", "Water flow", "Mechanism", "Amount passing", "Build-up", "Sticking")

STYLE = """
.section-head p{color:#51605f;font-size:1.02rem}.prose{max-width:800px}.prose p,.prose li{margin:0 0 13px}.prose h3,h3.sub{margin:34px 0 10px;font:400 1.6rem/1.2 var(--serif);letter-spacing:-.02em}
.hero{padding-top:clamp(48px,6vw,84px)}h1{font-size:clamp(2.5rem,5.6vw,5rem);line-height:1.02;letter-spacing:-.035em}h2{letter-spacing:-.025em}.hero-art{opacity:.6}.hero-art .core{inset:41%}
.top-links a{font-size:.8rem;padding:7px 9px}
figure{margin:26px 0;padding:18px;border:1px solid var(--line);border-radius:18px;background:#fff;box-shadow:0 8px 30px rgba(28,45,44,.035)}figure img{display:block;width:100%;max-width:1000px;height:auto;margin:auto}figcaption{max-width:1000px;margin:12px auto 0;color:#51605f;font-size:.92rem}
.scoreboard.three{grid-template-columns:repeat(3,1fr)}.score span{font-size:.92rem;line-height:1.5;color:#43544f}.score small{font-size:.82rem;color:#687671}
.steps9{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin:0;padding:0;list-style:none}.steps9 a{display:grid;grid-template-columns:38px 1fr;gap:12px;height:100%;padding:16px;text-decoration:none;border:1px solid #d6ded5;border-top:3px solid var(--aqua);border-radius:14px;background:#fffefa;transition:border-color .2s,box-shadow .2s}
.steps9 a:hover{box-shadow:0 12px 24px rgba(28,45,44,.1)}.steps9 .ml a{border-top-color:#a08ddc}.steps9 i{display:grid;place-items:center;width:36px;height:36px;border:1px solid #bcd0c5;border-radius:50%;color:#446b61;font:500 1rem var(--serif)}.steps9 b{display:block;font:400 1.14rem/1.2 var(--serif)}.steps9 span{display:block;margin-top:4px;color:#5a6968;font-size:.88rem;line-height:1.45}
.legend span{font-size:.8rem;text-transform:none;letter-spacing:0;font-weight:600}
.stage-card>p{color:#3f4f50;max-width:820px}.stage-card .q{margin:2px 0 10px;color:#2f6559;font:400 1.12rem/1.4 var(--serif)}
details.eq{margin:14px 0;border:1px solid #dde4da;border-radius:12px;background:#f6f7f0}details.eq>summary{padding:10px 15px;cursor:pointer;color:#365b53;font-size:.92rem;font-weight:650}details.eq .row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px 28px;padding:14px 17px;border-top:1px solid #dde4da;align-items:center}
.stage-kind .tag{text-transform:none;letter-spacing:0;font-size:.8rem;font-weight:600}details.eq .row>*{min-width:0}details.eq .eq-label{margin:0 0 8px;color:#5b736b;font-size:.86rem;font-weight:650}details.eq .f{overflow-x:auto;overflow-y:hidden;padding:4px 0}details.eq p{margin:0;color:#43544f;font-size:.91rem;line-height:1.6}
.gives{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;margin-top:12px;color:#46665f;font-size:.9rem}.gives b{font-weight:650}
.route-lab>p,.route-lab .big{color:#c3d1cb!important;font-size:1rem!important}.route-tabs button{font-size:.88rem;font-weight:600;padding:9px 14px}.route-body{display:grid;grid-template-columns:1fr 1fr;gap:20px 34px;margin:18px 0 20px}.route-body h4{margin:0 0 4px;color:var(--mint);font:400 1.25rem var(--serif)}.route-body p{margin:0;color:#d6e2dc}.route-body small{display:block;margin-bottom:2px;color:#95aea5;font-size:.84rem}
.route-chain{min-height:0}.route-chain span{font-size:.84rem}.route-chain span.off{opacity:.38;border-style:dashed}
.tool{padding:28px 30px;border:1px solid var(--line);border-radius:20px;background:var(--card);box-shadow:var(--shadow)}.tool .route-tabs{margin-top:0}.tool .route-tabs button{color:#365b53;border-color:#bfd0c6}.tool .route-tabs button[aria-pressed=true]{color:var(--night)}
.tool label{display:block;margin:16px 0 4px;font-size:.96rem}.tool input[type=range]{width:100%;height:26px;accent-color:#2f8576}.tool input:focus-visible{outline:3px solid var(--amber);outline-offset:3px}.read{margin:18px 0 8px;font-size:1.05rem}.read b{color:#2d665c;font:400 2.5rem/1 var(--serif);margin-left:6px}.meter{height:14px;border-radius:7px;background:#e3e8e0;overflow:hidden}.meter i{display:block;height:100%;background:linear-gradient(90deg,#64b8a6,#2f8576)}
.bars{margin:12px 0 10px}.bar{display:grid;grid-template-columns:250px 1fr;gap:14px;align-items:center;margin:8px 0;font-size:.95rem;line-height:1.3}.bt{display:flex;align-items:center;gap:9px;min-width:0}.bf{display:block;flex:none;height:18px;border-radius:0 5px 5px 0}.bv{white-space:nowrap;font-variant-numeric:tabular-nums}.bar.me .bl{font-weight:700}
.panel{padding:24px 28px;margin:16px 0;border:1px solid #dbe0d7;border-radius:18px;background:var(--card)}.panel h3{margin:0 0 8px;font:400 1.4rem/1.2 var(--serif)}.panel>p{max-width:820px;margin:8px 0 0;color:#3f4f50}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}.two .panel{margin:0}.panel ul{margin:0;padding-left:19px}.panel li{margin-bottom:10px}
.scroll{overflow-x:auto;margin:14px 0}table{width:100%;border-collapse:collapse;font-size:.95rem}th,td{padding:9px 14px 9px 0;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}th{font-weight:650}
.loop-card p{font-size:.93rem;color:#4b5a59}.loop-card .num{font-size:.82rem;letter-spacing:.02em}.principle b{font-size:.98rem}.principle p{font-size:.92rem;color:#4b5a59}
.future h2{font-size:clamp(1.6rem,2.6vw,2.2rem);line-height:1.12}.future p,.future-list li{font-size:.97rem;color:#d0ddd6}.future-list b{font-size:.95rem;letter-spacing:0}
.tl{display:grid;gap:14px;margin:0;padding:0;list-style:none}.tl li{padding:18px 22px;border:1px solid #dbe0d7;border-left:4px solid var(--amber);border-radius:12px;background:var(--card)}.tl li:last-child{border-left-color:#3c9388}.tl b{font:400 1.24rem var(--serif)}.tl p{margin:5px 0 0;color:#3f4f50}.tl .les{color:#77542d}
.words{columns:2;column-gap:34px;margin:0}.words div{break-inside:avoid;margin-bottom:16px}.words dt{font-weight:700}.words dd{margin:2px 0 0;color:#3f4f50;font-size:.96rem}
.hero-kicker{letter-spacing:.02em;text-transform:none;font-size:1rem;font-weight:600}.eyebrow{letter-spacing:.02em;text-transform:none;font-size:.95rem;font-weight:650}.hero-meta{text-transform:none;letter-spacing:0;font-size:.92rem;color:#b1c2bc}.brand{letter-spacing:.01em;text-transform:none;font-size:1rem}.paper-only{display:none}
.skip{position:absolute;left:-999px}.skip:focus{left:10px;top:8px;z-index:40;background:#fff;padding:7px 12px}
footer{font-size:.92rem}
@media(max-width:1080px){.hero-art{display:none}}
@media(max-width:900px){.steps9{grid-template-columns:1fr 1fr}.scoreboard.three{grid-template-columns:1fr}.two{grid-template-columns:1fr}details.eq .row{grid-template-columns:minmax(0,1fr)}.words{columns:1}}
@media(max-width:650px){.steps9{grid-template-columns:1fr}.route-body{grid-template-columns:1fr}.bar{grid-template-columns:1fr;gap:2px}figure{padding:10px}.panel,.tool{padding:18px}section{padding:52px 0}}
@page{size:A4;margin:13mm 13mm 15mm}
@media print{body{background:#fff}.tool,.screen{display:none!important}.paper-only{display:block}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}main{width:100%}section{padding:26px 0}h2{font-size:2.3rem}
.hero{padding:30px 38px!important;border-radius:16px}h1{font-size:3rem}footer{border-radius:16px;margin-top:20px}.section-head{break-inside:avoid;break-after:avoid;margin-bottom:18px}h3{break-after:avoid}
.stage-card{break-inside:auto}.stage-card .q,.stage-card>p,.stage-top,details.eq>summary{break-after:avoid}.stage-card>p{break-inside:avoid}details.eq{break-inside:avoid}.gives{break-before:avoid}.route-lab{break-inside:auto;box-decoration-break:clone;-webkit-box-decoration-break:clone}.route-print>div{break-inside:avoid;margin-top:16px;padding-top:14px;border-top:1px solid #344e50}
figure,.panel,.score,.scoreboard,.steps9 li,.loop-card,.principle,details.eq .row,.tl li,.bars,tr,.future,.learning-loop,.principles{break-inside:avoid}figure{margin:16px 0;padding:12px}figure img{max-height:135mm;width:auto;max-width:100%}.panel{padding:18px 22px;margin:12px 0}a{text-decoration:none}}
"""

JS = r"""
const $=i=>document.getElementById(i);
const rb=[...document.querySelectorAll('[data-r]')];
function route(i){const r=R[i];rb.forEach(b=>b.setAttribute('aria-pressed',b.dataset.r==i));$('r-t').textContent=r[0];$('r-e').textContent='Example: '+r[1];$('r-h').textContent=r[2];$('r-d').textContent=r[3];
$('r-c').innerHTML=S.map((s,k)=>`<span class="${[0,5,8].includes(k)||r[4].includes(k)?'':'off'}">${k}. ${s}</span>`).join('<b aria-hidden="true">→</b>')}
rb.forEach(b=>b.onclick=()=>route(+b.dataset.r));route(0);
const C={size:{n:'An uncharged molecule at a pressure of 5 bar. The wider the molecule compared with the pore, the more is held back.',x:v=>`Molecule radius: ${v.toFixed(2)} nm`,y:v=>`Typical pore radius: ${v.toFixed(2)} nm`,s:[8,8]},
charge:{n:'Bromoacetic acid, a small acid, on the nanofiltration membrane NF270. It becomes negatively charged as the water gets less acidic, and salt weakens the repulsion.',x:v=>`pH: ${v.toFixed(1)} (lower is more acidic)`,y:v=>`Dissolved salt: ${v} millimoles per litre`,s:[10,3]},
flow:{n:'Caffeine on the nanofiltration membrane NF270. Faster water along the membrane reduces the build-up at its surface.',x:v=>`Pressure: ${v.toFixed(0)} bar`,y:v=>`Speed of the water along the membrane: ${v.toFixed(1)} metres per second`,s:[4,4]}};
let k='size';const X=$('sx'),Y=$('sy');
function show(){const g=G[k],c=C[k],x=+X.value,y=+Y.value,v=g.r[y][x];$('lx').textContent=c.x(g.x[x]);$('ly').textContent=c.y(g.y[y]);X.setAttribute('aria-valuetext',c.x(g.x[x]));Y.setAttribute('aria-valuetext',c.y(g.y[y]));$('rv').textContent=Math.round(v)+'%';$('mt').style.width=v+'%'}
function pick(n){k=n;const g=G[k];X.max=g.x.length-1;Y.max=g.y.length-1;X.value=C[k].s[0];Y.value=C[k].s[1];$('t-n').textContent=C[k].n;document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===k));show()}
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>pick(b.dataset.k));X.oninput=Y.oninput=show;pick('size');
const L=[...document.querySelectorAll('.top-links a')],rail=document.querySelector('.top-links');let wait=false,cur='';
function track(){wait=false;const h=document.documentElement.scrollHeight-innerHeight;$('reading-progress-fill').style.transform=`scaleX(${h>0?Math.min(1,scrollY/h):0})`;
let a='';L.forEach(l=>{const e=$(l.hash.slice(1));if(e.getBoundingClientRect().top<=130)a=l.hash});if(scrollY>=h-4)a=L[L.length-1].hash;
if(a!==cur){cur=a;L.forEach(l=>{if(l.hash===a){l.setAttribute('aria-current','location');rail.scrollLeft=l.offsetLeft-rail.offsetLeft-rail.clientWidth/2+l.clientWidth/2}else l.removeAttribute('aria-current')})}}
addEventListener('scroll',()=>{if(!wait){wait=true;requestAnimationFrame(track)}},{passive:true});addEventListener('resize',track);track();
"""

FOR_PAPER = """() => {
  document.querySelectorAll('details').forEach(d => { d.open = true; const s = d.querySelector('summary'); s.style.listStyle = 'none'; s.textContent = d.querySelectorAll('.row').length > 1 ? 'Main equations' : 'Equation'; });
  const body = document.getElementById('r-body'), all = document.createElement('div'); all.className = 'route-print';
  document.querySelectorAll('[data-r]').forEach(b => { b.click(); const c = body.cloneNode(true); c.removeAttribute('id'); c.querySelectorAll('[id]').forEach(e => e.removeAttribute('id')); all.append(c); });
  body.replaceWith(all);
}"""


def img(name, alt, cap):
    d = base64.b64encode((OUT / "assets" / f"{name}.jpg").read_bytes()).decode()
    return f'<figure><img src="data:image/jpeg;base64,{d}" alt="{html.escape(alt)}"><figcaption>{cap}</figcaption></figure>'


def bars(rows, top):
    return '<div class="bars">' + "".join(
        f'<div class="bar{" me" if k == HD else ""}"><span class="bl">{NAME[k]}</span><span class="bt"><span class="bf" style="width:calc({v / top:.4f} * (100% - 92px));background:{COLOR[k]}"></span>'
        f'<span class="bv">{v:.1f} points</span></span></div>' for k, v in rows) + "</div>"


COLOR = {REF: "#8a9896", HD: "#2f8576", ADD: "#8d70cc", XGB: "#d48c3e", RF: "#5b8fc7", "Constant_Median": "#c9d0cb"}
assert set(COLOR) == set(COL)


def head(no, small, big, text):
    return f'<div class="section-head"><div><div class="eyebrow">{no}. {small}</div><h2>{big}</h2></div><p>{text}</p></div>'


def body(ex) -> str:
    T = transfer()
    mem, stu, mol = "membrane_lomo", "reference", "molecule"
    f1 = lambda x: f"{x:.1f}"
    order = ("Constant_Median", REF, HD, ADD, XGB, RF)
    chart = lambda t: bars([(k, mae(t, k)) for k in order], 20)
    low = lambda k: A["cv"][stu][k]["bands"][0]
    pf, io = T["pfas"], T["ions"]
    g = json.loads(ex)
    near = lambda v, t: int(np.argmin(np.abs(np.array(v) - t)))
    pct = lambda k, x, y: f"{g[k]['r'][near(g[k]['y'], y)][near(g[k]['x'], x)]:.0f}%"
    learned = {3, 4, 6}
    brief = ("Is it clear what was tested, and how?", "Size and speed of movement in water", "Share of each charged form at this acidity", "Pore size, spread and wall charge", "Flow and build-up, calculated together",
             "Weigh six possible mechanisms", "Size, drag, charge and ordered water", "From the membrane itself to the measured value", "Allow for substances that stick at first")
    cards = "".join(f'<li class="{"ml" if i in learned else ""}"><a href="#s{i}"><i>{i}</i><div><b>{s[0]}</b><span>{brief[i]}</span></div></a></li>' for i, s in enumerate(STAGES))
    stages = ""
    for i, (t, q, txt, eqs, out) in enumerate(STAGES):
        rows = "".join(f'<div class="row"><div><div class="eq-label">{a}</div><div class="f"><span class="k d" data-t="{html.escape(e)}"></span></div></div><p>{rich(w)}</p></div>' for a, e, w in eqs)
        d = f'<details class="eq"><summary>{"Show the equation" if len(eqs) == 1 else f"Show the {len(eqs)} main equations"}</summary>{rows}</details>' if eqs else ""
        tag = '<div class="stage-kind"><span class="tag">learning may adjust this step</span></div>' if i in learned else ""
        stages += f'<article class="stage" id="s{i}"><div class="stage-index">{i}</div><div class="stage-card"><div class="stage-top"><h3>{t}</h3>{tag}</div><p class="q">{q}</p><p>{txt}</p>{d}<div class="gives"><b>Result:</b> {out}</div></div></article>'
    rank = table(("Method", "New studies", "New membranes"), [(NAME[k], f"{RANK['studies'][k]:.0f}%", f"{RANK['membranes'][k]:.0f}%") for k in ("cutoff", REF, HD, ADD, XGB, RF)])
    printed = table(("Case", "Predicted rejection"), [(f"Uncharged molecule, radius {x} nm, in pores of 0.42 nm", pct("size", x, .42)) for x in (.2, .3, .4, .5)]
                    + [(f"Bromoacetic acid at pH {x}, 10 millimoles of salt per litre", pct("charge", x, 10)) for x in (2, 4, 7)] + [(f"Bromoacetic acid at pH 7, {y} millimoles of salt per litre", pct("charge", 7, y)) for y in (1, 100)]
                    + [(f"Caffeine at {x} bar, water moving at 0.5 metres per second", pct("flow", x, .5)) for x in (2, 10, 25)])
    return f"""
<section id="overview">{head(1, "Overview", "What the model does, and what we found", "HeatDraft is a computer model. You give it a dissolved substance, a filter membrane and the operating conditions, and it estimates what share of the substance the membrane holds back.")}
<div class="prose"><p>That share is called the <strong>rejection</strong>. At 90% rejection, the filtered water contains one tenth of the original concentration. At 20%, most of the substance passes through.</p>
<p>Water-treatment plants use two kinds of tight membrane. <strong>Reverse osmosis</strong> membranes are the tightest. <strong>Nanofiltration</strong> membranes are slightly more open and need less pressure. How much they remove depends on the substance, the membrane and the water: caffeine was typically rejected at 56% by one common nanofiltration membrane and at 93% by another. Measuring every combination is slow, so a reliable estimate helps to decide what to test.</p>
<p>Such an estimate can be calculated from physical laws, or a machine-learning program can find patterns in past measurements. HeatDraft combines the two in a particular way. The answer always comes from the physical calculation. The learning part may only adjust 19 quantities inside it, each within fixed limits.</p></div>
<div class="scoreboard three">
<div class="score"><strong>{f1(mae(stu, HD))} points</strong><span>Average difference between prediction and measurement for studies the model had never seen</span><small>Physics without learning: {f1(mae(stu, REF))}. Always guessing the middle value: {f1(mae(stu, "Constant_Median"))}.</small></div>
<div class="score"><strong>{RANK["studies"][HD]:.0f} of 100</strong><span>Pairs of membranes for which it named the better one, in studies it had never seen</span><small>Guessing: 50. Choosing the smaller size limit on the data sheet: {RANK["studies"]["cutoff"]:.0f}.</small></div>
<div class="score"><strong>1,501</strong><span>Published measurements in the main test, from 58 studies, 172 substances and 39 membranes</span><small>Every prediction was made for data hidden during training.</small></div></div>
<div class="principles">
<div class="principle"><div><b>Learning helped a little</b><p>For new substances the gain over the physics alone was reliable. For new studies and new membranes it was too small to be certain.</p></div></div>
<div class="principle"><div><b>Correcting the final answer worked at least as well</b><p>The same learning method, used to correct the predicted percentage, had an error of {f1(mae(stu, ADD))} points for new studies and {f1(mae(mol, ADD))} for new substances, where HeatDraft had {f1(mae(mol, HD))}.</p></div></div>
<div class="principle"><div><b>Use it to understand and plan</b><p>It gives a first estimate and shows which effect is behind it. A single prediction does not replace a test.</p></div></div></div></section>

<section id="map">{head(2, "The steps", "One prediction in nine steps", "The model follows the molecule from the water, through the membrane, to the filtered side. Each step calculates something the next one needs. Select a step to read about it in detail.")}
{img("f1_membrane3d", "Cut-away drawing of a membrane with dissolved molecules above it, pores through a thin layer, and a few molecules below", "The membrane in cross-section. Water is pushed through a very thin layer with pores of slightly different sizes. Dissolved molecules (orange) arrive with the water. Those held back collect near the surface, and a few pass through. The curve on the right shows how much of the substance is in the water at each depth.")}
<div class="legend"><span class="law"><i></i>Physical calculation only</span><span class="ml"><i></i>Learning may adjust quantities here</span></div>
<ol class="steps9">{cards}</ol></section>

<section id="routes">{head(3, "Mechanisms", "What holds a molecule back", "Molecules and pores are almost the same size, so small differences matter. Size is only one of several effects.")}
{img("f2_truescale3d", "Four molecules drawn above the pore openings of three membranes at the same scale", "Four substances above the pores of three real membranes, all drawn to the same scale. NF270 and NF90 are nanofiltration membranes and BW30 is a reverse osmosis membrane. The size ratio is the molecule’s radius divided by the pore’s radius. “Measured” is the middle value of the published rejections.")}
<div class="prose"><p>Carbamazepine, a medicine, is slightly wider than the typical NF270 pore, yet about half of it passes. In the model, the main reason is that pores vary in size and the wider ones carry far more water. The data do not prove this: equal but somewhat wider pores would explain the measurements almost as well.</p></div>
{img("f3_mechanisms3d", "Four cut-away pores illustrating size, unequal pores, charge and ordered water", "Four effects in a pore. (a) A molecule’s centre cannot come closer to the wall than its own radius. (b) Wider pores carry more water. (c) Charges on the wall repel molecules with the same charge. (d) Water close to the wall is ordered and shields a charge less well, so charged molecules avoid it.")}
<div class="route-lab"><h3>Six cases</h3><p>Different molecules are held back in different ways. A real case often involves more than one mechanism, and the model combines them.</p>
<div class="route-tabs" role="group" aria-label="Choose a case">{"".join(f'<button type="button" data-r="{i}" aria-pressed="false">{r[0]}</button>' for i, r in enumerate(ROUTES))}</div>
<div id="r-body"><div class="route-body" aria-live="polite"><div><h4 id="r-t"></h4><small id="r-e"></small><p id="r-h"></p></div><div><small>What matters most</small><p id="r-d"></p></div></div><div class="route-chain" id="r-c"></div></div>
<p style="margin:12px 0 0">Steps shown faintly have little or no influence in that case.</p></div>
{img("f4_routes3d", "Six cut-away drawings of ways a molecule can be held back or pass", "The six cases with one example molecule each. Red dots on the pore walls are negative charges.")}</section>

<section id="try">{head(4, "Try it", "Change the conditions", "These values come from the physical calculation before any learning. They show how the model behaves and are not measurements.")}
<div class="tool"><div class="route-tabs" role="group" aria-label="Choose what to vary"><button type="button" data-k="size">Molecule and pore size</button><button type="button" data-k="charge">Acidity and salt</button><button type="button" data-k="flow">Pressure and flow</button></div>
<p id="t-n" style="margin:6px 0 0"></p><label for="sx" id="lx"></label><input type="range" id="sx" min="0"><label for="sy" id="ly"></label><input type="range" id="sy" min="0">
<p class="read">Predicted rejection <b id="rv" aria-live="polite"></b></p><div class="meter"><i id="mt"></i></div></div>
<div class="paper-only"><p>The HTML version has sliders. These are some of its values; the acid and caffeine are on the membrane NF270.</p>{printed}</div></section>

<section id="equations">{head(5, "In detail", "The nine steps, one by one", "Each step starts with the question it answers. The equations are there if you want them, with every symbol explained, and can be skipped without losing the thread.")}
<div class="stage-list">{stages}</div>
<div class="panel" style="margin-top:22px"><h3>A worked example: caffeine on NF270</h3>{table(("Step", "Result"), (("Molecule and pore radius", "0.374 and 0.406 nanometres, so caffeine just fits a typical pore"), ("Charge", "None at this acidity (pH 6), so only size and drag matter"), ("Water flow", "72 litres per hour through each square metre"), ("Held back by the membrane itself", "73%"), ("After correcting for the build-up", "54%"), ("Measured in the experiment", "57%")))}<p>The correction for build-up changes the answer by 19 points here.</p></div></section>

<section id="learning">{head(6, "Learning", "What the model learns, and what it may not", "The calculation needs numbers that nobody measured for the exact piece of membrane in an experiment. The learning part estimates corrections to them from past measurements.")}
{img("f0_chain", "Diagram of the nine steps with the learned adjustments entering three of them", "Learned adjustments enter only at the steps shaded blue. The box at the lower right is used during training and not when predicting.")}
<div class="learning-loop"><div class="loop-card"><span class="num">First</span><h3>Predict and compare</h3><p>The model predicts a known measurement. It then works out how strongly the prediction reacts to each adjustable quantity.</p></div><div class="loop-arrow" aria-hidden="true">→</div>
<div class="loop-card"><span class="num">Then</span><h3>Share out the error</h3><p>Quantities with more influence get a larger share of the correction. Two methods based on decision trees learn which cases need which change.</p></div><div class="loop-arrow" aria-hidden="true">→</div>
<div class="loop-card"><span class="num">Finally</span><h3>Calculate again</h3><p>The whole calculation is repeated with the adjusted quantities. Nothing is added to the final answer.</p></div></div>
<div class="two" style="margin-top:20px"><div class="panel"><h3>How far it may go</h3>{table(("Quantity", "Largest change allowed"), (("Typical pore radius", "27% smaller to 38% larger"), ("Effective size of an uncharged molecule", "39% smaller to 64% larger"), ("Strength of the electrical charge", "about one third to three times"), ("How readily a substance dissolves in a reverse osmosis membrane", "about 30 times less to 30 times more"), ("Mixing of the water next to the membrane", "half to double")))}<p>These are the main ones of the 19.</p></div>
<div class="panel"><h3>What it is not allowed to do</h3><ul><li>Change the pore size according to the molecule. Pores do not change with what is being filtered.</li><li>Use acidity or salt content directly. The physical calculation already handles them.</li><li>Keep a change that does not improve predictions for studies set aside as a check.</li></ul>
<p>An adjusted number is not a measurement. Different combinations of changes can give the same rejection.</p></div></div>
<div class="prose"><h3>Is this better than correcting the answer?</h3><p>No. We let the same learning procedure correct the final percentage instead. For new membranes the two were about equally accurate. For new studies, correcting the answer was better by {f1(mae(stu, HD) - mae(stu, ADD))} points, which is within the uncertainty, and for new substances by {f1(mae(mol, HD) - mae(mol, ADD))} points, which is reliable. The benefit of adjusting physical quantities is therefore not accuracy. It is that you can see which quantity was changed and by how much, and compare it with known values.</p></div></section>

<section id="data">{head(7, "Data", "The measurements behind the model", "All data come from published studies. Checking them took longer than collecting them, and it changed the results.")}
<div class="panel">{table(("Source", "Measurements", "Above 80% rejection"), (("Organic contaminants (main set, 58 studies)", "1,501", "65%"), ("Organic contaminants, second collection", "2,160", "67%"), ("Mixed dissolved salts", "941", "52%"), ("Single dissolved salts", "644", "60%"), ("PFAS chemicals", "2,210", "83%"), ("Medicines, pesticides and PFAS from one 2025 study", "114", "71%"), ("Additional records, mainly table salt and dyes", "2,315", "65%")))}<p>Some measurements appear in more than one collection, so the numbers should not be added together.</p></div>
<div class="two"><div class="panel"><h3>Mistakes we found</h3><ul><li><strong>Mixed units.</strong> Part of one column was a factor of 10,000 too large compared with the rest.</li><li><strong>Estimates presented as data.</strong> Listed radii did not match each other. In 78% of the measurements the molecule appeared wider than the pore.</li><li><strong>Wrong molecules.</strong> 102 entries for PFAS chemicals described molecules without any fluorine.</li><li><strong>One study under two names.</strong> Two studies set aside for testing were also in the training data. We removed them and ran the test again.</li><li><strong>Mistakes of our own.</strong> The program had treated a group of antibiotics as charged at acidities where they are neutral, drawn nine molecules wrongly and read one concentration as a thousand times too high. We corrected these and repeated every test.</li></ul></div>
<div class="panel"><h3>What the studies leave out</h3><p>The main collection gives no water flow, temperature, salt content or water speed, so the model assumes standard values. Some recorded values also look like standard entries: the acidity is exactly pH 7.0 in 56% of cases, and the test lasted exactly 10 minutes in 51%.</p><h3 style="margin-top:20px">More data did not always help</h3><p>With 2,315 extra measurements, the average error for salts fell from {f1(np.mean(io[HD]))} to {f1(io["expanded"])} points, which is not certain with seven test studies. For PFAS and for the 2025 study the results became worse.</p></div></div></section>

<section id="results">{head(8, "Results", "How well does it predict?", "We hid whole groups of data during training and tested on those. The score is the average error in percentage points: predicting 80% when 70% was measured is an error of 10 points. Lower is better.")}
<div class="panel"><h3>Studies it had never seen</h3>{chart(stu)}<p>Correcting the final answer gives the smallest error, followed by HeatDraft. We checked whether the order would hold with a different set of studies. The advantage of correcting the final answer over the physics alone does. The differences between HeatDraft and the methods shown here could be due to chance, except the one to guessing.</p></div>
<div class="panel"><h3>Membranes it had never seen</h3>{chart(mem)}<p>HeatDraft has the smallest error here, but it is close to the physics alone, and the difference is within the uncertainty.</p></div>
<div class="panel"><h3>New substances on familiar membranes</h3>{chart(mol)}<p>The correction of the final answer and XGBoost are more accurate than HeatDraft here. The first difference is reliable, the second only just. Both can draw on similar molecules measured on the same membranes.</p></div>
<div class="two"><div class="panel"><h3>Substances that mostly pass through</h3><p style="margin:0 0 10px">Average error for new studies when the measured rejection was below 20%:</p>{table(("Method", "Error"), [(NAME[k], f"{low(k):.0f} points") for k in (REF, HD, ADD, XGB, RF)])}<p>All methods do badly. HeatDraft has the smallest error, but it also gives more false warnings: of about 61 predictions below 20%, 33 were wrong.</p></div>
<div class="panel"><h3>Choosing the better of two membranes</h3><p style="margin:0 0 10px">Share of pairs ordered correctly, where the results differed by at least 10 points:</p>{rank}<p>The simplest rule did as well as any model: choose the membrane with the smaller cut-off, the size limit stated by the manufacturer. For new membranes, learning made the ranking worse than the physics alone.</p></div></div>
{img("f7_landscape3d", "Three-dimensional plot of measured rejection against molecule size and pore size, and bars showing the share of high-rejection measurements in each source", "Left: measurements for uncharged molecules on nanofiltration membranes. The surface is what the physics predicts from size alone for one typical set of conditions. The wide scatter shows how much is not explained by size. Right: most published measurements lie above 80% rejection (dark blue).")}</section>

<section id="limits">{head(9, "Limits", "What it cannot do, and why", "A model is only useful if its weak points are known. These are the ones we found.")}
<div class="two"><div class="panel"><h3>Salts are treated too simply</h3><p>For dissolved salts, the physics alone did no better than guessing the middle value. Learning reduced the average error from {f1(io["zero"])} to {f1(np.mean(io[HD]))} points, but a random forest, which does not use the physical equations, reached {f1(np.mean(io[RF]))}. A likely reason is that the calculation treats each charged particle on its own. In real salt water, positive and negative ones must pass in balance.</p></div>
<div class="panel"><h3>Learning did not help for PFAS</h3><p>Before learning, the average error was {f1(pf["zero"])} points. After learning, five runs with different random starting points ranged from {f1(min(pf[HD]))} to {f1(max(pf[HD]))}. Correcting the final answer instead kept it close to {f1(np.mean(pf[ADD]))}. Almost all PFAS measurements are above 80%, so there are too few low values to learn from. We recommend using the model without its learned PFAS adjustments.</p></div></div>
<div class="panel"><h3>Laboratories disagree</h3>{table(("Substance on NF270", "Lowest study average", "Highest study average"), (("Carbamazepine (epilepsy medicine)", "6%", "87%"), ("Sulfamethoxazole (antibiotic)", "10%", "95%"), ("Caffeine", "12%", "82%")))}<p>Some of this comes from different conditions. But even among 48 pairs of studies with nearly equal acidity and pressure, results differed by 9.6 points on average. A model that knows only the substance, the membrane, the acidity and the pressure cannot match both. For these cases, 4.8 of HeatDraft’s average error of 15.8 points cannot be avoided this way.</p></div>
<div class="panel"><h3>Also keep in mind</h3><ul><li>It describes clean membranes in the laboratory, not old or dirty ones or full-size filters.</li><li>Pore sizes come from data sheets and earlier studies, not from the pieces that were tested.</li><li>Its uncertainty ranges are too narrow. Ranges meant to contain the true value 80% of the time did so in 59% to 79% of cases.</li><li>It has not yet been tested on measurements made after it was finished.</li></ul></div>
<div class="future" style="margin-top:18px"><div><h2>What should come next</h2><p>The two most useful steps, in our view.</p></div><ul class="future-list"><li><b>Test it on new measurements</b>Fix the model first, then measure. Record water flow, salt content and a standard salt test for every piece of membrane.</li><li><b>Let salts pass in balance</b>Calculate all dissolved salts together, and see how much of the error for salts disappears.</li></ul></div></section>

<section id="history">{head(10, "History", "How it was built, and what went wrong", "The present model is the last of several. Most of its rules exist because an earlier version failed without them.")}
<ol class="tl"><li><b>Learning from the table directly</b><p>The first version looked for patterns with standard machine learning. Below 90% rejection it was wrong by 28 points on average.</p><p class="les">Lesson: report high and low rejection separately, and hide whole studies when testing.</p></li>
<li><b>A calculation that always said 100%</b><p>One size effect was multiplied into every path through the membrane, so almost everything was predicted to be held back. A learned correction added to the answer hid the problem.</p><p class="les">Lesson: test the physics on its own before adding a correction, and always compare with a simple guess.</p></li>
<li><b>Mistakes in the equations</b><p>One wrong term gave 92% rejection in an example where 48% is correct. The correction for build-up at the surface was missing.</p><p class="les">Lesson: rebuild the calculation step by step and test each equation separately.</p></li>
<li><b>Learning that moved the wrong quantity</b><p>One version halved the pore size of a well-known membrane to make up for errors that came from the salts.</p><p class="les">Lesson: limit each quantity, and let the pore size depend only on the membrane.</p></li>
<li><b>The present version</b><p>Decision trees adjust the physical quantities within limits. Before finishing the thesis we repeated all comparisons and withdrew several earlier claims: the lead over other methods is too small to be certain, correcting the final answer works at least as well, and the PFAS result we had reported was the best of five runs.</p></li></ol>
{img("f13_development", "Chart of the average error in three tests for seven successive versions", "Average error (“miss”) of successive versions, all using the corrected physics and the same tests. Lower is better. Progress was uneven.")}</section>

<section id="words">{head(11, "Word list", "Technical terms used here", "Short explanations of the terms that appear in this document.")}
<dl class="words">{"".join(f"<div><dt>{a.replace('Average miss', 'Average error')}</dt><dd>{b.replace('the miss is', 'the error is')}</dd></div>" for a, b in GLOSSARY if a != "Fold")}</dl></section>"""


def main() -> None:
    from playwright.sync_api import sync_playwright
    ex = json.dumps(explorer_data(), separators=(",", ":"))
    css = re.search(r"<style>(.*?)</style>", SRC.read_text(encoding="utf-8"), re.S)[1]
    k = katex_files()
    kcss = (k / "katex.min.css").read_text(encoding="utf-8")
    fonts = (OUT / "assets" / "atlas_fonts.css").read_text(encoding="utf-8")
    nav = "".join(f'<a href="#{i}">{t}</a>' for i, t in SECTIONS)
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HeatDraft Project Atlas</title>
<style>{fonts}\n/*KATEX*/\n{css}\n{STYLE}</style></head><body>
<a class="skip" href="#overview">Skip to content</a><div class="reading-progress" aria-hidden="true"><span id="reading-progress-fill"></span></div>
<nav class="topbar" aria-label="Sections"><a class="brand" href="#top"><span class="brand-mark">H</span> HeatDraft Atlas</a><div class="top-links">{nav}</div></nav>
<header class="hero" id="top"><div class="hero-inner"><div class="hero-kicker">The HeatDraft project on one page</div>
<h1>How much of a contaminant does a membrane <em>hold back?</em></h1>
<p class="hero-copy">HeatDraft answers this with a physical calculation whose uncertain numbers are adjusted by learning from published measurements. This page explains how it works, how well it predicts and where it fails. No background in chemistry or computing is needed.</p>
<div class="hero-meta"><span>Version 2.4</span><span>Results of December 2026, as in the thesis paper</span></div></div>
<div class="hero-art" aria-hidden="true"><div class="ring"></div><div class="ring"></div><div class="ring"></div><div class="core">H₂O</div><i class="dot d1"></i><i class="dot d2"></i><i class="dot d3"></i></div></header>
<main>{body(ex)}</main>
<footer><div>HeatDraft Project Atlas. The numbers come from the same files as the thesis paper, which has the full equations and tables.</div><a class="backtop" href="#top">Back to the top</a></footer>
<!--SCRIPT--></body></html>"""
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome")
        pg = br.new_page()
        pg.set_content(doc)
        err = pg.evaluate(KATEX_JS, (k / "katex.js").read_text(encoding="utf-8").replace("export{Js as activate}", "export{Js as activate,rt as katex}"))
        assert not err, err
        doc = "<!DOCTYPE html>\n" + pg.evaluate("document.documentElement.outerHTML")
        # keep only the equation fonts that the page uses
        pg.set_content(doc.replace("/*KATEX*/", kcss))
        used = set(pg.evaluate("""() => [...new Set([...document.querySelectorAll('.katex *')].map(e => { const c = getComputedStyle(e); return c.fontFamily.split(',')[0].replace(/["']/g, '') + '|' + (parseInt(c.fontWeight) > 500 ? 'bold' : 'normal') + '|' + c.fontStyle; }))]"""))

        def face(q):
            b = q[0]
            key = "|".join((re.search(r"font-family:\s*[\"']?([\w ]+)", b)[1], re.search(r"font-weight:\s*(\w+)", b)[1].replace("400", "normal").replace("700", "bold"), re.search(r"font-style:\s*(\w+)", b)[1]))
            if key not in used:
                return ""
            f = re.search(r"url\(([^)]+\.woff2)\)", b)[1].strip("'\"")
            return re.sub(r"src:[^;}]+", f'src:url(data:font/woff2;base64,{base64.b64encode((k / f).read_bytes()).decode()}) format("woff2")', b)
        doc = doc.replace("/*KATEX*/", re.sub(r"@font-face\s*{[^}]*}", face, kcss))
        doc = doc.replace("<!--SCRIPT-->", f"<script>const G={ex},R={json.dumps(ROUTES, ensure_ascii=False)},S={json.dumps(SHORT)};{JS}</script>")
        loads = [u for u in re.findall(r'(?:href|src)="([^"]{1,80})|url\(["\']?([^)"\']{1,80})', doc) if not (u[0] or u[1]).startswith(("#", "data:"))]
        assert not loads, loads
        DST.parent.mkdir(exist_ok=True)
        DST.write_text(doc, encoding="utf-8", newline="\n")
        pg = br.new_context(offline=True, reduced_motion="reduce", color_scheme="light").new_page()
        pg.goto(DST.as_uri())
        pg.evaluate("document.fonts.ready.then(() => 1)")
        pg.evaluate(FOR_PAPER)
        pg.pdf(path=str(DST.with_suffix(".pdf")), prefer_css_page_size=True, print_background=True, outline=True, tagged=True, scale=0.74, display_header_footer=True,
               header_template="<span></span>", footer_template='<div style="width:100%;font:8px Segoe UI,Arial;color:#667;text-align:center"><span class="pageNumber"></span></div>')
        br.close()
    for f in (DST, DST.with_suffix(".pdf")):
        print(f.relative_to(ROOT), f.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
