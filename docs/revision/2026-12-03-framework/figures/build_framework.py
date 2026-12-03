"""Generate an editable draw.io figure and SVG from one geometry ledger.

The diagram describes a proposed framework, not an experimental result.
No data, measured gains, or implemented scheduling claims are depicted.
"""
from pathlib import Path
from html import escape
import json
import xml.etree.ElementTree as ET
import subprocess
import os
import shutil

ROOT = Path(__file__).resolve().parent
ROOT.mkdir(parents=True, exist_ok=True)
STEM = '核验成本感知的在线推测调度框架'
W, H = 1460, 980
INK = os.environ.get('INKSCAPE_BIN') or shutil.which('inkscape')
if not INK:
    raise SystemExit('Install Inkscape on PATH or set INKSCAPE_BIN to its executable.')
FONT = 'Microsoft YaHei'
TEXT = '#203346'
BLUE = '#355F88'
TEAL = '#337F76'
GRAY = '#778797'

nodes = [
    dict(id='request', x=60, y=175, w=350, h=165,
         lines=['请求与部署标识', '请求剖面与长度区间', '模型 · 精度 · 执行路径', '剩余服务量 H'],
         fill='#EEF2F6', stroke='#6F8192'),
    dict(id='evidence', x=60, y=465, w=350, h=150,
         lines=['证据状态', '各动作审计／失配计数', '配对时延与收益估计', '(profile, k, epoch)'],
         fill='#EEF2F6', stroke='#6F8192'),
    dict(id='audit_priority', x=510, y=250, w=390, h=140,
         lines=['主动核验选择', '通过机会 × 剩余收益', '核验成本与回本价值'],
         fill='#EDF4FC', stroke=BLUE),
    dict(id='dual_gate', x=510, y=465, w=390, h=140,
         lines=['独立双门控', '一致性门控 ∩ 收益下界', '选择可服务动作'],
         fill='#EDF4FC', stroke=BLUE),
    dict(id='shadow_audit', x=1020, y=175, w=360, h=150,
         lines=['影子配对核验', '执行 AR 与候选动作', '返回 AR 结果'],
         fill='#FFF4E7', stroke='#B17C3C'),
    dict(id='ar_service', x=1020, y=375, w=360, h=120,
         lines=['AR 服务', '无可部署动作', '直接返回 AR 结果'],
         fill='#F0F2F4', stroke='#7A8791'),
    dict(id='spec_service', x=1020, y=590, w=360, h=145,
         lines=['推测服务', '风险与收益门控均通过', 'RAISE 执行'],
         fill='#EAF5F1', stroke='#39816D'),
    dict(id='ledger', x=490, y=790, w=890, h=110,
         lines=['完整成本账本', '服务耗时 + 核验额外耗时 + 回退／切换开销'],
         fill='#EEF2F6', stroke='#6F8192'),
    dict(id='lifecycle', x=60, y=680, w=350, h=220,
         lines=['证据生命周期', '版本变化：重建证据', '首次失配：本 epoch 淘汰', '风险与收益独立判定'],
         fill='#FAFBFC', stroke='#9AA6B1'),
]

labels = [
    dict(id='title', x=60, y=25, w=1110, h=55, text=STEM, size=32, align='left', bold=True),
    dict(id='draft_note', x=1190, y=40, w=220, h=30, text='拟实现框架', size=20, align='right', color=GRAY),
    dict(id='state_header', x=60, y=130, w=350, h=35, text='状态与证据', size=26, align='left', bold=True),
    dict(id='actions_header', x=1020, y=130, w=360, h=35, text='执行动作', size=26, align='left', bold=True),
    dict(id='controller_header', x=510, y=190, w=390, h=40, text='在线决策控制器', size=26, bold=True),
    dict(id='fixed_cell', x=245, y=380, w=160, h=35, text='固定部署单元', size=20, align='left', color=GRAY),
    dict(id='audit_feedback_label', x=605, y=94, w=200, h=32, text='审计结果回写', size=20, fill='white', color=TEAL),
    dict(id='legend', x=490, y=930, w=890, h=30, text='实线：决策与执行      虚线：证据更新', size=20, color=GRAY),
]

edges = [
    dict(id='request_to_evidence', pts=[(235,341),(235,464)], arrow=True, color=BLUE),
    dict(id='evidence_to_controller', pts=[(411,540),(489,540)], arrow=True, color=BLUE),
    dict(id='controller_out', pts=[(921,440),(960,440)], arrow=False, color=BLUE),
    dict(id='decision_bus', pts=[(960,250),(960,662.5)], arrow=False, color=BLUE),
    dict(id='decision_audit', pts=[(960,250),(1019,250)], arrow=True, color=BLUE),
    dict(id='decision_ar', pts=[(960,435),(1019,435)], arrow=True, color=BLUE),
    dict(id='decision_spec', pts=[(960,662.5),(1019,662.5)], arrow=True, color=BLUE),
    dict(id='audit_to_ledger_bus', pts=[(1381,250),(1420,250)], arrow=False, color=GRAY),
    dict(id='ar_to_ledger_bus', pts=[(1381,435),(1420,435)], arrow=False, color=GRAY),
    dict(id='spec_to_ledger_bus', pts=[(1381,662.5),(1420,662.5)], arrow=False, color=GRAY),
    dict(id='cost_bus', pts=[(1420,250),(1420,845)], arrow=False, color=GRAY),
    dict(id='cost_to_ledger', pts=[(1420,845),(1381,845)], arrow=True, color=GRAY),
    dict(id='audit_feedback', pts=[(1200,174),(1200,110),(30,110),(30,540),(59,540)], arrow=True, color=TEAL, dashed=True),
    dict(id='cost_feedback', pts=[(489,845),(450,845),(450,590),(411,590)], arrow=True, color=TEAL, dashed=True),
]

mxfile = ET.Element('mxfile', host='app.diagrams.net', agent='Codex', version='24.7.17', pages='1')
diagram = ET.SubElement(mxfile,'diagram',id='audit_aware_speculation',name='在线推测调度框架')
model = ET.SubElement(diagram,'mxGraphModel',dx=str(W),dy=str(H),grid='0',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),math='0',shadow='0')
root = ET.SubElement(model,'root')
ET.SubElement(root,'mxCell',id='0')
ET.SubElement(root,'mxCell',id='1',parent='0')

def cell(cid,value,style,x,y,w,h):
    c=ET.SubElement(root,'mxCell',id=cid,value=value,style=style,vertex='1',parent='1')
    ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    return c

cell('controller_group','',f'rounded=1;arcSize=7;whiteSpace=wrap;html=1;fillColor=none;strokeColor={BLUE};strokeWidth=1.5;dashed=1;dashPattern=5 4;fontSize=24;fontFamily={FONT};',490,175,430,540)

for n in nodes:
    val='<b>'+escape(n['lines'][0])+'</b>'+'<br>'+'<br>'.join(escape(t) for t in n['lines'][1:])
    st=f'rounded=1;arcSize=7;whiteSpace=wrap;html=1;fillColor={n["fill"]};strokeColor={n["stroke"]};strokeWidth=1.5;fontSize=24;fontColor={TEXT};fontFamily={FONT};align=center;verticalAlign=middle;spacing=10;'
    cell(n['id'],val,st,n['x'],n['y'],n['w'],n['h'])

for e in edges:
    st=f'edgeStyle=none;html=1;rounded=0;strokeColor={e["color"]};strokeWidth=2;startArrow=none;endArrow={"block" if e["arrow"] else "none"};endFill=1;endSize=7;'
    if e.get('dashed'): st+='dashed=1;dashPattern=7 5;'
    c=ET.SubElement(root,'mxCell',id=e['id'],value='',style=st,edge='1',parent='1')
    g=ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
    ET.SubElement(g,'mxPoint',x=str(e['pts'][0][0]),y=str(e['pts'][0][1]),attrib={'as':'sourcePoint'})
    ET.SubElement(g,'mxPoint',x=str(e['pts'][-1][0]),y=str(e['pts'][-1][1]),attrib={'as':'targetPoint'})
    if len(e['pts'])>2:
        arr=ET.SubElement(g,'Array',attrib={'as':'points'})
        for x,y in e['pts'][1:-1]: ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))

for l in labels:
    st=f'text;html=1;strokeColor=none;fillColor={l.get("fill","none")};align={l.get("align","center")};verticalAlign=middle;whiteSpace=wrap;fontSize={l["size"]};fontStyle={1 if l.get("bold") else 0};fontColor={l.get("color",TEXT)};fontFamily={FONT};'
    cell(l['id'],escape(l['text']),st,l['x'],l['y'],l['w'],l['h'])

ET.indent(mxfile,space='  ')
drawio_path=ROOT/(STEM+'.drawio')
ET.ElementTree(mxfile).write(drawio_path,encoding='utf-8',xml_declaration=True)

svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
     '<rect width="100%" height="100%" fill="white"/>', '<defs>']
for color in (BLUE,GRAY,TEAL):
    mid='arrow'+color.replace('#','')
    svg.append(f'<marker id="{mid}" viewBox="0 0 9 9" refX="8" refY="4.5" markerWidth="9" markerHeight="9" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L9,4.5 L0,9 Z" fill="{color}"/></marker>')
svg.append('</defs>')
svg.append(f'<rect x="490" y="175" width="430" height="540" rx="8" fill="none" stroke="{BLUE}" stroke-width="1.5" stroke-dasharray="5 4"/>')

for n in nodes:
    svg.append(f'<rect x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="8" fill="{n["fill"]}" stroke="{n["stroke"]}" stroke-width="1.5"/>')

for e in edges:
    coords=' '.join(f'{x},{y}' for x,y in e['pts'])
    style=f'fill="none" stroke="{e["color"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    if e['arrow']: style+=f' marker-end="url(#arrow{e["color"].replace("#","")})"'
    if e.get('dashed'): style+=' stroke-dasharray="7 5"'
    svg.append(f'<polyline points="{coords}" {style}/>')

for n in nodes:
    line_height=34
    start=n['y']+n['h']/2-(len(n['lines'])-1)*line_height/2
    for i,t in enumerate(n['lines']):
        svg.append(f'<text x="{n["x"]+n["w"]/2}" y="{start+i*line_height}" font-family="{FONT}" font-size="24" font-weight="{600 if i==0 else 400}" fill="{TEXT}" text-anchor="middle" dominant-baseline="central">{escape(t)}</text>')

for l in labels:
    if l.get('fill'):
        svg.append(f'<rect x="{l["x"]}" y="{l["y"]}" width="{l["w"]}" height="{l["h"]}" fill="{l["fill"]}"/>')
    align=l.get('align','center')
    xx=l['x'] if align=='left' else (l['x']+l['w'] if align=='right' else l['x']+l['w']/2)
    anchor={'left':'start','right':'end','center':'middle'}[align]
    svg.append(f'<text x="{xx}" y="{l["y"]+l["h"]/2}" font-family="{FONT}" font-size="{l["size"]}" font-weight="{600 if l.get("bold") else 400}" fill="{l.get("color",TEXT)}" text-anchor="{anchor}" dominant-baseline="central">{escape(l["text"])}</text>')
svg.append('</svg>')
svg_path=ROOT/(STEM+'.svg')
svg_path.write_text('\n'.join(svg),encoding='utf8')

(ROOT/'geometry.json').write_text(json.dumps({'canvas':[W,H],'nodes':nodes,'labels':labels,'edges':edges},ensure_ascii=False,indent=2),encoding='utf8')

for extension, extras in [('png',['--export-width=2920']),('pdf',[])]:
    out=ROOT/(STEM+'.'+extension)
    proc=subprocess.run([str(INK),str(svg_path),'--export-area-page','--export-type='+extension,'--export-filename='+str(out),*extras],capture_output=True,timeout=60)
    if proc.returncode or not out.is_file(): raise RuntimeError(repr(proc.stdout)+repr(proc.stderr))
    print(out)
print(drawio_path)
