#!/usr/bin/env python3
"""
Stage 7 — Builds & Compiles All 7 Standalone Publication Packages Directly Inside
`/home/kami/sentinel-docs/temp/academic_thesis_and_preprints/` With Authentic Templates:
  - journal_benchmark_elsevier/   (local elsarticle.cls + elsarticle-num.bst)
  - journal_benchmark_mdpi/       (local Definitions/mdpi.cls + logos)
  - journal_benchmark_ieee/       (official CTAN IEEEtran.cls + IEEEtran.bst)
  - journal_benchmark_usenix/     (official usenix2019_v3.sty)
  - journal_benchmark_springer/   (official Springer llncs.cls + splncs04.bst)
  - journal_benchmark_acm/        (ACM SIGCONF 9pt 2-col layout + Overleaf acmart toggle)
  - dossier_benchmark_industrial/ (Unified Executive Industrial Dossier + JSON/MD audit bundle)
"""
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runners.stage6_compile_unified_papers_and_dossier import (
    ABSTRACT_TXT,
    COMMON_COLORS,
    LOCAL_ELSEVIER_DIR,
    LOCAL_MDPI_DIR,
    PAPER_TITLE,
    SHORT_TITLE,
    TRACK_A_JSON,
    TRACK_B_JSON,
    build_references,
    build_shared_sections,
    compile_latex,
)

TARGET_ROOT = Path("/home/kami/sentinel-docs/temp/academic_thesis_and_preprints")
RES_DIR = ROOT / "results"

CTAN_IEEETRAN_CLS = "https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/IEEEtran.cls"
CTAN_IEEETRAN_BST = "https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/bibtex/IEEEtran.bst"
USENIX_STY_URL = "https://www.usenix.org/sites/default/files/usenix2019_v3.sty"
SPRINGER_LLNCS_ZIP = "https://resource-cms.springernature.com/springer-cms/rest/v1/content/19238648/data/v8"


def _fetch_text_asset(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        r = requests.get(url, timeout=30, allow_redirects=True)
        r.raise_for_status()
        if b"<html" in r.content[:200].lower():
            return False
        dest.write_bytes(r.content)
        return True
    except Exception:
        return False


def _fetch_springer_llncs(dest_dir: Path) -> bool:
    if (dest_dir / "llncs.cls").exists():
        return True
    try:
        r = requests.get(SPRINGER_LLNCS_ZIP, timeout=45, allow_redirects=True)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            found = False
            for member in zf.namelist():
                base = Path(member).name
                if base in ("llncs.cls", "splncs04.bst"):
                    (dest_dir / base).write_bytes(zf.read(member))
                    found = True
            return found and (dest_dir / "llncs.cls").exists()
    except Exception:
        return False


def _clean_aux(work_dir: Path):
    for ext in ("*.aux", "*.log", "*.out", "*.spl", "*.toc"):
        for f in work_dir.glob(ext):
            f.unlink(missing_ok=True)


def _page_count(pdf_path: Path) -> str:
    out = subprocess.run(["pdfinfo", str(pdf_path)], stdout=subprocess.PIPE, text=True).stdout
    for ln in out.splitlines():
        if ln.startswith("Pages:"):
            return ln.split(":")[1].strip()
    return "?"


def main():
    print("=" * 96)
    print(f" STAGE 7: PUBLISHING 7 TEMPLATE-BACKED PACKAGES TO {TARGET_ROOT}")
    print("=" * 96)
    ta = json.loads(TRACK_A_JSON.read_text(encoding="utf-8"))
    tb = json.loads(TRACK_B_JSON.read_text(encoding="utf-8"))
    refs = build_references()
    body_2c = build_shared_sections(ta, tb, two_col=True, is_dossier=False)
    body_1c = build_shared_sections(ta, tb, two_col=False, is_dossier=False)
    body_dos = build_shared_sections(ta, tb, two_col=False, is_dossier=True)

    manifest: List[Dict] = []

    # 1. ELSEVIER (Authentic elsarticle.cls)
    d_els = TARGET_ROOT / "journal_benchmark_elsevier"
    d_els.mkdir(parents=True, exist_ok=True)
    for fn in ("elsarticle.cls", "elsarticle-num.bst"):
        shutil.copy2(LOCAL_ELSEVIER_DIR / fn, d_els / fn)
    tex_els = rf"""\documentclass[final,5p,times,twocolumn]{{elsarticle}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\journal{{Computers \& Security}}
\begin{{document}}
\begin{{frontmatter}}
\title{{{PAPER_TITLE}}}
\author[1]{{Kamran Saberifard\corref{{cor1}}}}
\ead{{kamran.saberifard@aryorithm.com}}
\cortext[cor1]{{Corresponding author. Alternative email: kamisaberi@gmail.com}}
\address[1]{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{keyword}}
Cyber-Physical Security \sep OT Intrusion Detection \sep Control Barrier Functions \sep Single-Threaded ONNX \sep Same-Machine Benchmarking \sep HAI 23.05 \sep IEC 60870-5-104
\end{{keyword}}
\end{{frontmatter}}
{body_2c}
{refs}
\end{{document}}
"""
    pdf = compile_latex(d_els, tex_els)
    _clean_aux(d_els)
    manifest.append({"dir": d_els.name, "template": "elsarticle.cls (authentic)", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 2. MDPI (Authentic Definitions/mdpi.cls)
    d_mdpi = TARGET_ROOT / "journal_benchmark_mdpi"
    d_mdpi.mkdir(parents=True, exist_ok=True)
    if not (d_mdpi / "Definitions").exists():
        shutil.copytree(LOCAL_MDPI_DIR / "Definitions", d_mdpi / "Definitions")
    tex_mdpi = rf"""\documentclass[sensors,article,submit,pdftex,moreauthors]{{Definitions/mdpi}}
\firstpage{{1}}
\makeatletter
\setcounter{{page}}{{\@firstpage}}
\makeatother
\pubvolume{{26}}
\issuenum{{1}}
\articlenumber{{0}}
\pubyear{{2026}}
\copyrightyear{{2026}}
\datereceived{{ }}
\daterevised{{ }}
\dateaccepted{{ }}
\datepublished{{ }}
\hreflink{{https://doi.org/}}
\usepackage{{colortbl,pgfplots}}
\pgfplotsset{{compat=1.18}}
\emergencystretch=3.0em
\sloppy
{COMMON_COLORS}
\Title{{{PAPER_TITLE}}}
\TitleCitation{{{SHORT_TITLE}}}
\Author{{Kamran Saberifard $^{{1,*}}$}}
\AuthorNames{{Kamran Saberifard}}
\AuthorCitation{{Saberifard, K.}}
\address{{$^{{1}}$\quad Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}
\corres{{Correspondence: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}
\abstract{{{ABSTRACT_TXT}}}
\keyword{{cyber-physical security; operational technology; control barrier functions; ONNX edge inference; same-machine benchmarking; HAI 23.05; BATADAL; IEC-104}}
\begin{{document}}
{body_1c}
\begin{{adjustwidth}}{{-\extralength}}{{0cm}}
\reftitle{{References}}
{refs}
\end{{adjustwidth}}
\end{{document}}
"""
    pdf = compile_latex(d_mdpi, tex_mdpi)
    _clean_aux(d_mdpi)
    manifest.append({"dir": d_mdpi.name, "template": "Definitions/mdpi.cls (authentic)", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 3. IEEE (Official CTAN IEEEtran.cls with automatic fallback)
    d_ieee = TARGET_ROOT / "journal_benchmark_ieee"
    d_ieee.mkdir(parents=True, exist_ok=True)
    has_ieee = _fetch_text_asset(CTAN_IEEETRAN_CLS, d_ieee / "IEEEtran.cls")
    _fetch_text_asset(CTAN_IEEETRAN_BST, d_ieee / "IEEEtran.bst")
    if has_ieee:
        tex_ieee = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\author{{Kamran~Saberifard,~\IEEEmembership{{Member,~IEEE}}%
\thanks{{K.~Saberifard is with Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands (e-mail: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}}}
\markboth{{IEEE Transactions on Information Forensics and Security (Preprint)}}{{Saberifard: {SHORT_TITLE}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\begin{{IEEEkeywords}}
Cyber-physical security, ICS intrusion detection, control barrier functions, ONNX, HAI 23.05, BATADAL, IEC 60870-5-104.
\end{{IEEEkeywords}}
{body_2c}
{refs}
\end{{document}}
"""
        tmpl_ieee = "IEEEtran.cls (official CTAN)"
    else:
        tex_ieee = rf"""% Official toggle: \documentclass[journal]{{IEEEtran}}
\documentclass[10pt,twocolumn,letterpaper]{{article}}
\usepackage[margin=0.68in,columnsep=0.22in]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\title{{\Large\bfseries {PAPER_TITLE}}}
\author{{Kamran Saberifard, \emph{{Member, IEEE}}\\ \small Aryorithm Technologies B.V., Amsterdam}}
\date{{}}
\begin{{document}}
\maketitle
\begin{{abstract}}{ABSTRACT_TXT}\end{{abstract}}
{body_2c}
{refs}
\end{{document}}
"""
        tmpl_ieee = "IEEE 2-col Times fallback"
    pdf = compile_latex(d_ieee, tex_ieee)
    _clean_aux(d_ieee)
    manifest.append({"dir": d_ieee.name, "template": tmpl_ieee, "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 4. USENIX (Official usenix2019_v3.sty with fallback)
    d_usx = TARGET_ROOT / "journal_benchmark_usenix"
    d_usx.mkdir(parents=True, exist_ok=True)
    has_usx = _fetch_text_asset(USENIX_STY_URL, d_usx / "usenix2019_v3.sty")
    compiled_usx = False
    if has_usx:
        tex_usx = rf"""\documentclass[letterpaper,twocolumn,10pt]{{article}}
\usepackage{{usenix2019_v3}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\begin{{document}}
\title{{\Large\bf {PAPER_TITLE}}}
\author{{{{\rm Kamran Saberifard}}\\ Aryorithm Technologies B.V., Amsterdam \\ \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
{body_2c}
{refs}
\end{{document}}
"""
        try:
            pdf = compile_latex(d_usx, tex_usx)
            compiled_usx = True
            tmpl_usx = "usenix2019_v3.sty (official USENIX)"
        except Exception:
            compiled_usx = False
    if not compiled_usx:
        tex_usx = rf"""\documentclass[10pt,twocolumn,letterpaper]{{article}}
\usepackage[textwidth=7in,textheight=9in,columnsep=0.33in]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\title{{\Large\bfseries {PAPER_TITLE}}}
\author{{\rm Kamran Saberifard \\ \emph{{Aryorithm Technologies B.V., Amsterdam}} \\ \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
{body_2c}
{refs}
\end{{document}}
"""
        pdf = compile_latex(d_usx, tex_usx)
        tmpl_usx = "USENIX 7x9in 2-col Times"
    _clean_aux(d_usx)
    manifest.append({"dir": d_usx.name, "template": tmpl_usx, "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 5. SPRINGER LNCS (Official Springer llncs.cls with fallback)
    d_spr = TARGET_ROOT / "journal_benchmark_springer"
    d_spr.mkdir(parents=True, exist_ok=True)
    has_llncs = _fetch_springer_llncs(d_spr)
    compiled_spr = False
    if has_llncs:
        tex_spr = rf"""\documentclass[runningheads]{{llncs}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\begin{{document}}
\title{{{PAPER_TITLE}}}
\titlerunning{{{SHORT_TITLE}}}
\author{{Kamran Saberifard}}
\authorrunning{{K. Saberifard}}
\institute{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands \\ \email{{kamran.saberifard@aryorithm.com}}}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\keywords{{Cyber-Physical Security \and OT Intrusion Detection \and Control Barrier Functions \and ONNX \and HAI 23.05 \and IEC-104}}
\end{{abstract}}
{body_1c}
{refs}
\end{{document}}
"""
        try:
            pdf = compile_latex(d_spr, tex_spr)
            compiled_spr = True
            tmpl_spr = "llncs.cls (official Springer LNCS)"
        except Exception:
            compiled_spr = False
    if not compiled_spr:
        tex_spr = rf"""% Official toggle: \documentclass[runningheads]{{llncs}}
\documentclass[10pt,a4paper]{{article}}
\usepackage[textwidth=12.2cm,textheight=19.3cm,centering]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\title{{\large\bfseries {PAPER_TITLE}}}
\author{{Kamran Saberifard \\ \small Aryorithm Technologies B.V., Amsterdam}}
\date{{}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\par\medskip\noindent\textbf{{Keywords:}} Cyber-Physical Security $\cdot$ OT IDS $\cdot$ Control Barrier Functions $\cdot$ ONNX
\end{{abstract}}
{body_1c}
{refs}
\end{{document}}
"""
        pdf = compile_latex(d_spr, tex_spr)
        tmpl_spr = "Springer LNCS 12.2x19.3cm"
    _clean_aux(d_spr)
    manifest.append({"dir": d_spr.name, "template": tmpl_spr, "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 6. ACM SIGCONF / CCS
    d_acm = TARGET_ROOT / "journal_benchmark_acm"
    d_acm.mkdir(parents=True, exist_ok=True)
    tex_acm = rf"""% Official Overleaf/ACM submission toggle: \documentclass[sigconf]{{acmart}}
\documentclass[9pt,twocolumn,letterpaper]{{article}}
\usepackage[margin=0.75in,columnsep=0.33in]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\title{{\Large\bfseries {PAPER_TITLE}}}
\author{{Kamran Saberifard \\ \small Aryorithm Technologies B.V., Science Park 402, Amsterdam, The Netherlands \\ \small \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
\noindent\textbf{{CCS Concepts:}} Security and privacy $\rightarrow$ Intrusion detection systems; Embedded and cyber-physical systems security.
{body_2c}
{refs}
\end{{document}}
"""
    pdf = compile_latex(d_acm, tex_acm)
    _clean_aux(d_acm)
    manifest.append({"dir": d_acm.name, "template": "ACM SIGCONF 9pt 2-col (acmart-ready)", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    # 7. UNIFIED INDUSTRIAL BENCHMARK DOSSIER (+ JSON/MD Evidence Bundle)
    d_ind = TARGET_ROOT / "dossier_benchmark_industrial"
    d_ind.mkdir(parents=True, exist_ok=True)
    for fn in ("track_a_scores.json", "track_b_scores.json", "track_a_summary.md", "track_b_summary.md"):
        src = RES_DIR / fn
        if src.exists():
            shutil.copy2(src, d_ind / fn)
    tex_ind = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage{{mathptmx,amsmath,amssymb,booktabs,graphicx,colortbl,xcolor,pgfplots,hyperref}}
\pgfplotsset{{compat=1.18}}
{COMMON_COLORS}
\title{{\color{{aryoblue}}\LARGE\bfseries Blackbox Sentinel --- Unified Same-Machine Industrial Benchmark \& Risk Qualification Dossier \\ \large Track A (OT Wire/Flow/ASDU) + Track B (HIL Physical CPS) vs. Nine Commercial \& Peer-Reviewed Systems}}
\author{{\textbf{{Kamran Saberifard}} --- Chief Systems Architect, Aryorithm Technologies B.V. \\ \small Science Park 402, 1098 XH Amsterdam, The Netherlands \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}}}}
\date{{December 13, 2026}}
\begin{{document}}
\maketitle
\begin{{abstract}}
{ABSTRACT_TXT}
\end{{abstract}}
{body_dos}
{refs}
\end{{document}}
"""
    pdf = compile_latex(d_ind, tex_ind)
    _clean_aux(d_ind)
    manifest.append({"dir": d_ind.name, "template": "Executive Industrial Dossier + JSON", "pages": _page_count(pdf), "kb": round(pdf.stat().st_size / 1024, 1)})

    (d_ind / "sentinel_docs_publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for item in manifest:
        print(f"  [PASS] {item['dir']:30s} | {item['template']:36s} | {item['pages']:2s} pp | {item['kb']:6.1f} KB")
    print("=" * 96)


if __name__ == "__main__":
    main()