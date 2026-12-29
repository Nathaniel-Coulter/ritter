"""Portable local typesetting and table helpers."""
from .paths import *
import math,re,shutil,subprocess
header=r"""\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.83in,top=0.83in,bottom=0.82in,headheight=15pt,headsep=15pt]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,xcolor,fancyhdr,hyperref}
\definecolor{navy}{HTML}{142F4B}
\definecolor{sea}{HTML}{006A68}
\hypersetup{colorlinks=true,linkcolor=sea,citecolor=sea,urlcolor=sea,pdfauthor={Nathaniel Coulter}}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt plus 1pt}
\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.11}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\color{navy}RESIDUAL FORECASTS \quad / \quad PORTFOLIO RESEARCH}
\fancyhead[R]{\small\sffamily\color{sea}N. COULTER}
\fancyfoot[L]{\small\sffamily\color{navy}Equity factor portfolios}
\fancyfoot[R]{\small\sffamily\color{navy}\thepage}
\renewcommand{\headrulewidth}{.3pt}
\newcommand{\topic}[1]{\par{\Large\sffamily\bfseries\color{navy}#1}\par\vspace{2pt}}
\newcommand{\sub}[1]{\par\smallskip{\large\sffamily\bfseries\color{sea}#1}\par\nobreak}
\newcommand{\fig}[3]{\par\smallskip{\centering\includegraphics[width=#2\linewidth]{#1.pdf}\par}
{\small\textbf{Figure \stepcounter{figure}\thefigure.} #3\par}}
\newcommand{\note}[1]{{\small\color{navy}#1\par}}
\newcommand{\m}{\,\mathrm{m}}
\newcommand{\bp}{\,\mathrm{bp}}
\newcommand{\tr}{^\top}
\raggedbottom\emergencystretch=2em
"""
def table(title,heads,rows,align=None,space=4,size='small'):
    headers=heads.split('|')
    def row(vals):
        assert len(vals)==len(headers),(headers,vals)
        return ' & '.join(map(str,vals))+r' \\'+'\n'
    body=''.join(r'\midrule'+'\n' if r is None else row(r) for r in rows)
    spec=align or 'l'+'r'*(len(headers)-1)
    return (r'\par\smallskip{\small\stepcounter{table}\textbf{Table \thetable.} '+title+
            r'\par}\nobreak{\centering\setlength{\tabcolsep}{'+str(space)+r'pt}'+ 
            chr(92)+size+r'\begin{tabular}{@{}'+spec+r'@{}}\toprule'+'\n'+row(headers)+
            '\\midrule\n'+body+r'\bottomrule\end{tabular}\par}'+'\n')
def n(x,k=2):
    if not math.isfinite(x):return '---'
    return f'{x:,.{k}f}'.replace('-',r'$-$')
def m(x,k=2):return n(x/1e6,k)
def sign(x,k=2):
    return ('+' if x>0 else '')+n(x,k)
def exp(x):
    a,b=f'{x:.2e}'.split('e')
    return '$'+a+r'\times 10^{'+str(int(b))+'}$'
def compile_tex(folder,source,output):
    env=os.environ.copy()
    tmp=directory(WORK/'tex')
    if os.name=='nt':
        env.update(LOCALAPPDATA=str(tmp),APPDATA=str(tmp))
    env['TECTONIC_CACHE_DIR']=str(directory(BASE/'private'/'texcache'))
    dest=directory(WORK/('tex_'+source))
    cmd=['tectonic','--keep-logs','--outdir',str(dest),source+'.tex']
    if env.get('RITTER_OFFLINE')=='1':cmd.insert(1,'--only-cached')
    subprocess.run(cmd,cwd=target(folder),env=env,check=True)
    log=(dest/(source+'.log')).read_text(errors='replace')
    for line in log.splitlines():
        if 'Overfull' in line or 'Missing character' in line or 'undefined' in line:print(line)
    shutil.copyfile(dest/(source+'.pdf'),target(output))
