from pathlib import Path
import json
import math
import statistics
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
COMMIT = '6945a37b2bb78c663b739ad25534535d75f9f696'
BASE = f'https://github.com/Tristan156/safespec-raise/blob/{COMMIT}/'
OUT = ROOT / 'results_review.docx'

def read(name):
    return json.loads((REPO / 'experiments' / 'results' / name).read_text(encoding='utf-8'))

e2e, cost = read('e2e_llama.json'), read('gamma_beta_sweep.json')
orig, dist = read('mu_original.json'), read('mu_distilled.json')
gate = read('gate_sweep_a100.json')
om = {r['profile']: r for r in orig['rows']}
dm = {r['profile']: r for r in dist['rows']}
metrics = {
    'reviewed_commit': COMMIT,
    'review_date_local': '2026-12-05 Asia/Shanghai',
    'scope': 'Committed source and summaries only; no GPU execution or server raw-log access.',
    'llama_lcc_decode_time_reduction_pct_from_reported_medians': (1-e2e['lcc']['cand_med']/e2e['lcc']['ar_med'])*100,
    'distill_median_mu_change_pct': (dist['mu_median']/orig['mu_median']-1)*100,
    'distill_mean_profile_mu_change_pct': (dist['mu_mean']/orig['mu_mean']-1)*100,
    'distill_pooled_mu_change_pct': ((sum(r['tokens'] for r in dist['rows'])/sum(r['rounds'] for r in dist['rows']))/(sum(r['tokens'] for r in orig['rows'])/sum(r['rounds'] for r in orig['rows']))-1)*100,
    'distill_profiles_worse': [p for p in om if dm[p]['mu'] < om[p]['mu']],
    'uniform_gate_audit_count': sum(r['audits'] for r in gate['results'].values()),
    'reported_38_vs_83_count_reduction_pct': (83-38)/83*100,
    'zero_failure_nmin_at_alpha_005': {str(e): math.ceil(math.log(.05)/math.log1p(-e)) for e in [.1,.01,.001]},
    'cost_probe_thresholds_not_actual_engine_boundary': {p:[{'L':r['L'],'mu_star':r['mu_star'],'less_than_4':r['mu_star']<4,'less_than_5':r['mu_star']<5} for r in rows] for p,rows in cost.items()},
}
(ROOT/'verified_summary.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
for name in ['Normal','Title','Heading 1','Heading 2','Header','Footer']:
    st = doc.styles[name]
    st.font.name = 'Times New Roman'
    st.font.color.rgb = RGBColor.from_string('111111')
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    rf.set(qn('w:eastAsia'),'宋体')
    for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        rf.attrib.pop(qn('w:'+attr),None)
doc.styles['Normal'].font.size = Pt(12)
doc.styles['Normal'].paragraph_format.line_spacing = 1.1
doc.styles['Normal'].paragraph_format.space_after = Pt(6)
for name,size in [('Title',18),('Heading 1',15),('Heading 2',12)]:
    st = doc.styles[name]
    st.font.size = Pt(size)
    st.paragraph_format.keep_with_next = True
    st.paragraph_format.space_before = Pt(8)
    st.paragraph_format.space_after = Pt(6)
for b in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
    b.set(qn('w:val'),'nil')
header = sec.header.paragraphs[0]
header.text = 'GitHub结果审阅与补强路线    2026年12月5日'
header.runs[0].font.size = Pt(9)
footer = sec.footer.paragraphs[0]
footer.alignment = 2
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)

def p(text,bold=False):
    para=doc.add_paragraph();para.add_run(text).bold=bold;return para

def h(text,level=1,new=False):
    para=doc.add_heading(text,level)
    if new: para.paragraph_format.page_break_before=True
    return para

def link(para,label,url):
    hyp=OxmlElement('w:hyperlink')
    hyp.set(qn('r:id'),para.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True))
    run=OxmlElement('w:r');pr=OxmlElement('w:rPr')
    color=OxmlElement('w:color');color.set(qn('w:val'),'175A8C');pr.append(color)
    run.append(pr);t=OxmlElement('w:t');t.text=label;run.append(t);hyp.append(run);para._p.append(hyp)

def source(label,path):
    para=doc.add_paragraph();para.paragraph_format.space_after=Pt(4)
    para.add_run('核查位置：').font.size=Pt(10)
    link(para,label,BASE+path)
    return para

def table(headers,rows,widths):
    tab=doc.add_table(rows=1,cols=len(headers));tab.autofit=False
    for i,w in enumerate(widths): tab.columns[i].width=Inches(w)
    for i,v in enumerate(headers):tab.rows[0].cells[i].text=v
    for values in rows:
        row=tab.add_row()
        for i,v in enumerate(values):row.cells[i].text=str(v)
    for j,row in enumerate(tab.rows):
        pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if j==0:pr.append(OxmlElement('w:tblHeader'))
        for i,cell in enumerate(row.cells):
            cell.width=Inches(widths[i]);tc=cell._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for side,val in [('top','65'),('bottom','65'),('left','75'),('right','75')]:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),val);e.set(qn('w:type'),'dxa');margins.append(e)
            tc.append(margins)
            borders=OxmlElement('w:tcBorders')
            for side in ['top','bottom','left','right']:
                e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
            tc.append(borders)
            if j==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9EFF5');tc.append(sh)
            for para in cell.paragraphs:
                para.paragraph_format.line_spacing=1.0;para.paragraph_format.space_after=Pt(2)
                for run in para.runs:run.font.size=Pt(10.5);run.bold=(j==0)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)

doc.add_heading('现有结果能否支撑中文核心投稿',0)
p('审稿视角评估与一周补强路线',True)
p('审阅版本：Tristan156/safespec-raise，提交6945a37，2026年12月5日。已对照新增源代码、提交的结果摘要与相关原始文献；未访问服务器逐请求日志，未运行GPU实验。')
h('一、判断：有研究基础，尚不建议立即转投')
p('本轮已增加第二组模型、上下文成本扫描和候选正向速度信号，较单一模型的旧稿有实质进展。但目前还没有把同一执行器、同一收益定义与完整主动核验策略连成可复核的证据链。若按“新方法已实现可靠加速”投稿，我仍会要求补足关键证据。')
table(['已完成结果','能成立的结论','投稿仍缺什么'],[
    ('Llama lcc：1.0438×','该批数据的解码时间中位数下降约4.20%。','输出一致性、配对区间；完整控制器的净收益。'),
    ('另外两剖面：0.8352×、0.7147×','加速条件随任务变化，需要选择动作。','证明控制器能及时避开减速，且核验开销可回收。'),
    ('Qwen与Llama成本、μ扫描','跨模型比较已有基础。','测量路径、验证块长度与推进上界统一。'),
    ('38对83次核验的仿真','给定预筛与失败位置后，可减少部分检查。','实际调用新评分；用真实成本、同H及独立部署集评价。'),
    ('蒸馏前后μ','中位数仅约+0.24%，6/10剖面下降。','不能作为已证实的加速贡献；先核对训练与评估划分。'),
],[1.65,2.2,2.65])
p('这不是设定一个“至少加速多少才够核心”的门槛。约4%的收益在严格验证后也可能有价值；但它目前属于另一条候选执行路径，尚不能承担SafeSpec-Online的主方法结论。')
source('新增速度结果','experiments/results/e2e_llama.json')

h('二、先修正三处实验与结论的对应关系',new=True)
h('1. 新的μ与速度脚本采用另一种执行路径',2)
p('e2e_speedup.py和mu_eval.py每轮令dlog=target logits，再产生第一候选；第一候选因而必然与target argmax相同。原RAISE则从draft logits产生候选。新方案可以单独定义，但它的μ不能直接解释为原路径的草稿接受长度。新脚本还保留了失配后的目标修正前向，未使用RAISE增量回退内核。')
p('建议：先固定第一候选来源、bonus token、失配修正、KV裁剪和EOS规则，让成本标定、μ、速度和门控都调用同一个执行器。旧结果按各自路径保留，避免把不同引擎的数据拼接为一个方法的验证。')
source('速度脚本第20–44行','experiments/e2e_speedup.py#L20-L44')
h('2. 当前成本扫描不能推出所标注的可行边界',2)
p('成本脚本测k+1=5的验证块，并用μmax=5判断可行；现有新脚本每轮最多推进k=4，没有全部接受后的bonus。按同一近似数值，仅将容量线改为4，会得到下表。由于验证形状及修正成本仍未统一，下表用于指出口径冲突，不能代替真实执行器的加速边界。')
table(['模型与长度','已测阈值μ*','与推进上界4的关系'],[
    ('Qwen，1k至12k','4.3803至5.5435','六点均超过4。'),
    ('Llama，8k','4.0546','超过4。'),
    ('Llama，12k','4.2402','超过4。'),
],[2.1,1.7,2.7])
source('标定形状与容量判断','experiments/gamma_beta_sweep.py#L30-L71')
h('3. 1.0438×需要先做小规模严格复核',2)
p('现脚本默认每剖面20请求，各跑一次且顺序固定为AR后候选，只保存中位数与极值，未保存输出。候选计时从prefill后开始，尚非含审计的全生命周期端到端时间。另需统一首个EOS终止，避免块内部出现EOS后仍继续计数。优先复核lcc：保存逐请求输出、长度、配对耗时，交替执行顺序并做计时重复。以请求为单位计算配对收益区间，不能将同请求的重复计时当作新的独立请求。')

h('三、主动核验还没有完成方法验证',new=True)
p('38对83的结果没有调用audit_priority.py中的评分或select_next_audit。它使用已知失败位置、静态FEAS过滤及固定成本3.35、收益0.15；FEAS依赖的qwen_unified.json未提交。“去回本”消融还把H从1000改为300，不能单独检验模块作用。')
p('更关键的是，A100旧门控中lcc虽29次零失配，记录的单位token时延变化却为+27.75%，即减速；仿真仍给它固定正收益。旧Qwen门控与新Llama速度属于不同模型/路径，不能互相填补。零误部署也来自同一核验轨迹的标签，尚非独立后续服务结果。')
source('仿真定义与成本参数','experiments/audit_sim.py#L14-L51')
h('要证明新评分，必须比较的简单基线',2)
table(['策略','相同设置下的用途'],[
    ('AR；始终启用固定动作','给出无核验成本与无准入控制的参照。'),
    ('均匀核验，首个失配停止','隔离预筛和核验排序的贡献。'),
    ('简单回本规则＋收益/成本排序','同风险门、同检查点；按预计剩余净收益相对补证成本排序，不用Beta通过概率。'),
    ('完整评分Ψ','实际调用新代码；与简单规则比较累计净收益和准入时间。'),
],[2.55,3.95])
p('所有策略共享相同请求流、H、核验预算、初始pilot和风险要求，只能看到当时已观测的信息。用留出的后续请求评价部署；完整账本计入pilot、预筛、核验、失败试探、切换和控制耗时。核验次数减少54.2%不等于GPU时间减少54.2%。')
h('风险结论与训练划分',2)
p('现门控ε=0.10、α=0.05、零失配需29次。在独立同分布等假设成立时，它针对的是失配概率低于10%的检验，不是“总体零风险”。同口径ε=1%需299次，ε=0.1%需2995次；跨动作、跨窗口还需分配错误预算。可以明确研究“预定样本零失配门控”，不能从有限样本推导未来绝不失配。')
p('蒸馏数据脚本在剩余样本为空时会回退使用全量样本，且未实际写出注释承诺的重叠标记。应先查训练样本ID再使用该对照。Llama门控脚本还包含未定义的格式化变量，公开仓库暂未见完整的Llama门控结果。')

h('四、调研后的优先改进路线',new=True)
h('1. 用成熟动态草稿执行器验证现有模型配对',2)
p('首选Transformers官方assisted generation，对照固定长度与动态置信度停止。它能复用现有Llama模型，优先减少自研循环造成的额外开销。官方确有Llama-3.1-8B＋Llama-3.2-1B的4090贪心结果，但不是我们A100长上下文的收益预测。先用匹配安装版本的小批请求验证，动态策略作为已有方法引用。')
q=p('实现依据：');link(q,'Hugging Face动态推测解码','https://huggingface.co/blog/dynamic_speculation_lookahead')
h('2. 若草稿单步仍贵，增加无需独立草稿模型的动作',2)
p('vLLM官方提供n-gram路径，可在代码与重复文本上测试，减少独立draft前向。先只接一种轻量动作，使用同一vLLM的AR为对照，再让本文控制器实际启用或拒绝该动作。裸引擎的加速归引擎；本文贡献由控制后扣除核验开销的增量体现。若这条路无效，再评估EAGLE头的接入，不建议本周同时扩展多种架构。')
q=p('实现依据：');link(q,'vLLM官方推测解码','https://docs.vllm.ai/en/latest/features/speculative_decoding/')
h('3. 把方法焦点收敛到“获取启用证据的成本”',2)
p('2026年11月30日提交的When to Speculate, When to Learn已研究剩余服务期、投入完成时间和机会成本。因此“有限H＋回本”本身不再是充分的新颖性主张。该文主要控制在线草稿训练；本文可研究支付AR配对审计成本、获取一致性及收益证据的决策，但需要对上述简单基线显示独立价值。')
q=p('近邻工作：');link(q,'When to Speculate, When to Learn','https://arxiv.org/abs/2612.00081')
p('先让每个动作使用自身的成本、收益与剩余同类请求数，并计入已启用动作的机会成本。进一步可检验“双门联合通过”的补证决策：当前Ψ只估计风险门通过概率，却未估计收益区间最终能否过门，可能高估部署机会。联合估计须在pilot后冻结、以独立轨迹验证，不预设优于简单规则。')
p('一致性诊断可参考Vega-Fafnir对验证形状及KV数值差异的分析，避免把小margin回退当作已解决方案。正温度缩放不会改变纯贪心argmax，不能靠温度扫描补成采样实验。')
q=p('诊断依据：');link(q,'Vega-Fafnir','https://arxiv.org/abs/2611.27554');q.add_run('；');link(q,'Draft Calibration','https://arxiv.org/abs/2611.33111')

h('五、一周内应完成的最小闭环',new=True)
table(['阶段','具体任务','完成后应留下的证据'],[
    ('第1天','统一执行器、预算/EOS、计时与路径标识；修Llama门控脚本。','一份执行协议；小批逐token一致性记录。'),
    ('第2天','优先复核Llama lcc，再测两个减速/失配剖面；并行验证Qwen。','两组模型的原始配对JSONL、成本与收益区间。'),
    ('第3–4天','在同H、同预算下实际调用控制器；比较简单回本策略。','逐事件决策日志与完整成本账本。'),
    ('第5天','用短、中、长窗口及混合剖面回放，保持策略信息可见性一致。','累计净收益曲线、核验秒数、启用覆盖率。'),
    ('第6天','独立后续集核验；补真实随机采样小范围讨论或限定贪心范围。','与所声明保证一致的评价，而非换温度的贪心结果。'),
    ('第7天','按最终成立的贡献重写正文，压缩旧表格。','主文保留结论所需图表，细节移至附录。'),
],[.8,2.85,2.85])
p('这是一周的优先顺序，不是GPU工时承诺。第2天若没有可复核的正收益动作，或第4天完整策略始终不优于简单规则，应及时调整主张，停止堆叠更多训练和模型。')
h('达到这些条件后，才建议以新方法主线转投',2)
p('（1）至少有一个经严格配对复核、通过所声明一致性要求的正收益动作；两组模型的成本、风险和准入结果可对照。（2）完整控制器在预先指定的混合场景中优于匹配的简单策略，扣除所有核验成本后仍有实用净收益；同时报告没有优势的场景。（3）短窗口拒绝、长窗口启用及失配淘汰都由当时证据驱动，后续服务集独立评价。')
p('若只能实现“安全地保持AR”，可作为保守策略验证，但不足以支撑“有效加速”主结论；若只能复现成熟引擎加速，也不足以支撑控制器创新。上述条件是本项目的投稿检查标准，不是任何期刊的固定录用门槛。')
h('正文收敛为一条贡献线',2)
p('围绕“推测动作的核验投入如何转化为有限服务期内的净收益”组织全文。建议保留四幅主图：动作成本与收益分布、累计净收益、核验支出及启用时间、独立部署集风险与覆盖率；主表集中展示匹配基线。原RAISE优化、普通SFT及硬件扫描用于解释机制或放入附录，不再并列成多个主方法贡献。')
p('最终判断：现在已有值得继续推进的材料；最优先的投入是统一执行链并验证主动核验的增量。完成这一轮后，才能有依据评价中文核心投稿竞争力，不能据现有摘要数字承诺录用。',True)

doc.core_properties.title = '现有结果能否支撑中文核心投稿'
doc.core_properties.subject = '提交6945a37的证据核查与补强路线'
doc.core_properties.author = 'Research review'
doc.save(OUT)
print(OUT)
print(json.dumps(metrics,ensure_ascii=False,indent=2))
